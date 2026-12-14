"""A batched rally env on the GPU (MuJoCo Warp): N copies of the twin's right arm swinging the paddle at N balls.

Two Warp models stepped in lockstep, as in the CPU twin (roplay.rally.twin): the arm at the robot's 2 ms
step, servo targets at the profile's rate (100 Hz), and the ball scene (roplay.sim.warp_pingpong) at
2 kHz, its paddle following the arm's flange FK, interpolated over the 2 ms chunks of each tick.

The arm model is the twin's G2 reduced to what a rally moves: the right arm's 7 joints are live (same
bodies, inertias, actuators, controller damping and gravity compensation as the twin), every other
joint (base, torso, head, left arm, both grippers) is frozen at the twin's pose (a rigid body), and
nothing collides (the rally's own safety gate checks the paddle's clearances kinematically). The
frozen torso is the one modelling change vs the CPU twin, where the torso's servos give a little
under the swing (scripts/warp/bench_rally_arm.py measures what that costs).

    tw = RallyTwin(seed=0, contact="published")          # the template: pose, table frame, paddle mount
    env = WarpRally(tw, n=4096)
    env.reset()                                          # every world at the twin's current arm state
    env.launch(pos, vel, spin)                           # (n, 3) balls, table frame
    env.tick(q_cmd)                                      # (n, 7) servo targets (rad), one 10 ms tick
    env.arm_q(), env.blade(), env.ball.ball_pos(), env.ball.touches()

Commands are clipped to the profile's safe range and to `cap` rad/s per tick (default: the profile's
0.3 rad/s; a twin-only higher cap as in RallyTwin(vel_override=...)); clipped ticks are counted per world.
Offline only (float32).
"""
from __future__ import annotations

import math
from typing import Optional

import mujoco
import numpy as np
import warp as wp

from roplay.sim import ping_pong_scene as pps
from roplay.sim.warp_pingpong import WarpPingPong

CHUNK = 0.002
# 12-13 (as roplay.rally.twin.PADDLE_STEP_FIX): no re-pose after the chunks (it read as a blade at rest for the
# next tick's first chunk), the rotation interpolated with the position. False = the old stepping.
PADDLE_STEP_FIX = True
# 12-14: arm_model copies the live twin's body inertials (the mounted paddle's mass on the gripper). False = the bare
# model's bodies (before 12-14).
CARRY_MOUNT_MASS = True


def _axis_quat(axis, ang) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    s = math.sin(ang / 2)
    return np.array([math.cos(ang / 2), *(a * s)])


def _qmul(a, b) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.asarray(a, float), np.asarray(b, float))
    return q


def arm_model(tw) -> tuple:
    """The reduced arm model for RallyTwin `tw`: (MjModel, joint names, paddle site name)."""
    from roplay.sim.g2_model import load_model
    from roplay.sim.view import add_stage

    live_m, live_d = tw.robot.m, tw.robot.d
    keep = list(tw.kin.joints)
    spec = load_model()
    add_stage(spec)
    # freeze every other joint at the twin's value: fold its motion into the body's frame, then drop it
    for j in list(spec.joints):
        if j.name in keep:
            continue
        b = j.parent
        q = float(live_d.joint(j.name).qpos[0]) - float(j.ref)
        if j.type == mujoco.mjtJoint.mjJNT_SLIDE:
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, np.asarray(b.quat, float))
            b.pos = np.asarray(b.pos, float) + R.reshape(3, 3) @ (np.asarray(j.axis, float) * q)
        elif j.type == mujoco.mjtJoint.mjJNT_HINGE:
            assert np.allclose(j.pos, 0.0), j.name
            b.quat = _qmul(b.quat, _axis_quat(j.axis, q))
        else:
            raise NotImplementedError(f"joint {j.name} type {j.type}")
    for a in list(spec.actuators):
        if a.target not in keep:
            spec.delete(a)
    for e in list(spec.equalities):
        spec.delete(e)
    for p in list(spec.pairs):
        spec.delete(p)
    for x in list(spec.excludes):
        spec.delete(x)
    for j in list(spec.joints):
        if j.name not in keep:
            spec.delete(j)
    for g in spec.geoms:
        g.contype = 0
        g.conaffinity = 0
    # the paddle: the same site PaddleKin adds (tool tcp + mount)
    side = "r" if tw.cfg.arm == "right" else "l"
    km = tw.kin.m
    s = km.site("paddle")
    spec.body(f"gripper_{side}_base_link").add_site(name="paddle", pos=np.array(s.pos), quat=np.array(s.quat))
    m = spec.compile()
    # the arm's joint / actuator numbers as the live twin has them (controller damping moved into the actuator)
    for name in keep:
        jl, jm = live_m.joint(name).id, m.joint(name).id
        dl, dm = live_m.jnt_dofadr[jl], m.jnt_dofadr[jm]
        for f in ("dof_damping", "dof_armature", "dof_frictionloss"):
            getattr(m, f)[dm] = getattr(live_m, f)[dl]
        m.jnt_range[jm] = live_m.jnt_range[jl]
        m.jnt_actfrcrange[jm] = live_m.jnt_actfrcrange[jl]
        m.jnt_actfrclimited[jm] = live_m.jnt_actfrclimited[jl]
        al, am = live_m.actuator(name).id, m.actuator(name).id
        for f in ("actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange", "actuator_forcerange",
                  "actuator_forcelimited", "actuator_ctrllimited"):
            getattr(m, f)[am] = getattr(live_m, f)[al]
    if CARRY_MOUNT_MASS:
        # 12-14: the arm's bodies carry the live twin's inertials (RallyTwin(mount=) adds the paddle + sleeve to the
        # gripper body: roplay.rally.mount); a fresh load_model() has the bare gripper
        for b in range(1, m.nbody):
            name = m.body(b).name
            try:
                bl = live_m.body(name).id
            except KeyError:
                continue
            for f in ("body_mass", "body_ipos", "body_iquat", "body_inertia"):
                getattr(m, f)[b] = getattr(live_m, f)[bl]
        mujoco.mj_setConst(m, mujoco.MjData(m))
    return m, keep, "paddle"


@wp.func
def _qm(q: wp.quat) -> wp.mat33:
    a, b, c, d = q[0], q[1], q[2], q[3]
    return wp.mat33(a * a + b * b - c * c - d * d, 2.0 * (b * c - a * d), 2.0 * (b * d + a * c),
                    2.0 * (b * c + a * d), a * a - b * b + c * c - d * d, 2.0 * (c * d - a * b),
                    2.0 * (b * d - a * c), 2.0 * (c * d + a * b), a * a - b * b - c * c + d * d)


@wp.kernel
def _blade_k(site: int, A: wp.mat33, b: wp.vec3, site_xpos: wp.array2d[wp.vec3], site_xquat: wp.array2d[wp.quat],
             out_p: wp.array[wp.vec3], out_q: wp.array[wp.quat], prev_p: wp.array[wp.vec3], prev_q: wp.array[wp.quat]):
    """Blade centre + rotation in the table frame (geometry.blade_rotation: columns tool y, tool z, tool x)."""
    w = wp.tid()
    prev_p[w] = out_p[w]
    prev_q[w] = out_q[w]
    p = A @ site_xpos[w, site] + b
    R = A @ _qm(site_xquat[w, site])
    Rb = wp.mat33(R[0, 1], R[0, 2], R[0, 0], R[1, 1], R[1, 2], R[1, 0], R[2, 1], R[2, 2], R[2, 0])
    q = wp.quat_from_matrix(Rb)  # (x, y, z, w)
    out_p[w] = p
    out_q[w] = wp.quat(q[3], q[0], q[1], q[2])


@wp.kernel
def _interp(prev_p: wp.array[wp.vec3], new_p: wp.array[wp.vec3], a: float, out: wp.array[wp.vec3]):
    w = wp.tid()
    out[w] = prev_p[w] + a * (new_p[w] - prev_p[w])


@wp.kernel
def _interp_q(prev_q: wp.array[wp.quat], new_q: wp.array[wp.quat], a: float, out: wp.array[wp.quat]):
    """Normalised lerp prev -> new by share a (the shorter way round); a tick's turn is small."""
    w = wp.tid()
    q0 = prev_q[w]
    q1 = new_q[w]
    s = float(1.0)
    if q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3] < 0.0:
        s = -1.0
    x0 = q0[0] + a * (s * q1[0] - q0[0])
    x1 = q0[1] + a * (s * q1[1] - q0[1])
    x2 = q0[2] + a * (s * q1[2] - q0[2])
    x3 = q0[3] + a * (s * q1[3] - q0[3])
    nn = wp.sqrt(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3)
    if nn < 1.0e-12:
        out[w] = q1
    else:
        out[w] = wp.quat(x0 / nn, x1 / nn, x2 / nn, x3 / nn)


@wp.kernel
def _cmd(q_in: wp.array2d[float], lo: wp.array[float], hi: wp.array[float], step_max: float, act: wp.array[int],
         ctrl: wp.array2d[float], clipped: wp.array[int]):
    """Servo target: inside the safe range and within step_max of the last target (else clipped, counted)."""
    w = wp.tid()
    c = int(0)
    for i in range(act.shape[0]):
        a = act[i]
        prev = ctrl[w, a]
        v = wp.clamp(q_in[w, i], lo[i], hi[i])
        v = wp.clamp(v, prev - step_max, prev + step_max)
        if v != q_in[w, i]:
            c = 1
        ctrl[w, a] = v
    clipped[w] = clipped[w] + c


class WarpRally:
    def __init__(self, tw, n: int, cap: Optional[float] = None, graph: bool = True, contact: Optional[str] = None):
        import mujoco_warp as mjw

        self.mjw, self.n, self.tw = mjw, n, tw
        self.mjm, self.joints, site = arm_model(tw)
        m = self.mjm
        prof = tw.robot.profile
        self.rate = prof.control.joint_servo_rate_hz
        self.substeps = max(1, round(1.0 / self.rate / m.opt.timestep))
        self.cap = cap if cap is not None else prof.control.max_joint_vel_rad_s
        self.chunks = max(1, round(1.0 / self.rate / CHUNK))
        self.graph = graph
        self.m = mjw.put_model(m)
        self.d = mjw.make_data(m, nworld=n, nconmax=1, njmax=64)
        self._site = m.site(site).id
        self._qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self.joints])
        self._dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in self.joints])
        self._act = wp.array(np.array([m.actuator(j).id for j in self.joints], np.int32), dtype=int)
        rng = [prof.safe_range(j) for j in self.joints]
        self._lo = wp.array(np.array([r[0] for r in rng], np.float32), dtype=float)
        self._hi = wp.array(np.array([r[1] for r in rng], np.float32), dtype=float)
        # base frame -> table frame (the twin's TableFrame), composed with world -> base of the frozen base
        md = mujoco.MjData(m)
        mujoco.mj_forward(m, md)
        bb = md.body(prof.base_frame)
        Rbw = bb.xmat.reshape(3, 3)
        A = tw.table.R @ Rbw.T
        b = tw.table.t - A @ bb.xpos
        self._A, self._b = wp.mat33(*A.flatten().astype(np.float32)), wp.vec3(*b.astype(np.float32))
        self.ball = WarpPingPong(n, contact=contact or tw.scene.contact, air=tw.scene.air, graph=graph)
        z3 = lambda: wp.zeros(n, dtype=wp.vec3)  # noqa: E731
        self.blade_p, self.prev_p, self.interp_p = z3(), z3(), z3()
        self.blade_q, self.prev_q = wp.zeros(n, dtype=wp.quat), wp.zeros(n, dtype=wp.quat)
        self.interp_q = wp.zeros(n, dtype=wp.quat)
        self.use = wp.ones(n, dtype=int)
        self.q_cmd = wp.zeros((n, len(self.joints)), dtype=float)
        self.clipped = wp.zeros(n, dtype=int)
        self._graph = None
        self._warm()
        self.reset()

    # --- state -----------------------------------------------------------------------------
    def reset(self, qpos=None, qvel=None, ctrl=None, mask=None) -> None:
        """Worlds (all, or those in `mask` (n,) bool) to the twin's arm state now, or the given (n, 7) arrays;
        their blade from FK (no paddle velocity carried over), their ball parked."""
        live = self.tw.robot
        q0 = np.array(live.joint_positions(self.joints))
        qd0 = np.array([live.d.qvel[live.m.jnt_dofadr[live.m.joint(j).id]] for j in self.joints])
        c0 = np.array([live.d.ctrl[live.m.actuator(j).id] for j in self.joints])
        sel = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        if mask is None:
            self.mjw.reset_data(self.m, self.d)
            self.d.time.fill_(float(live.now()))
            self.clipped.zero_()
        Q, V, C = self.d.qpos.numpy(), self.d.qvel.numpy(), self.d.ctrl.numpy()
        acts = self._act.numpy()
        for arr, adr, val in ((Q, self._qadr, q0 if qpos is None else qpos), (V, self._dadr, qd0 if qvel is None else qvel),
                              (C, acts, c0 if ctrl is None else ctrl)):
            v = np.broadcast_to(np.asarray(val, np.float32), (self.n, len(adr)))
            arr[np.ix_(sel, adr)] = v[sel]
        self.d.qpos.assign(Q)
        self.d.qvel.assign(V)
        self.d.ctrl.assign(C)
        if mask is not None:
            cl = self.clipped.numpy()
            cl[sel] = 0
            self.clipped.assign(cl)
        self.mjw.forward(self.m, self.d)
        self._blade()
        self._blade()  # (prev = now)
        use = sel.astype(np.int32)
        bp, bq = self.blade_p.numpy(), self.blade_q.numpy()
        self.ball.set_paddle(bp, bq, use=use)
        self.ball.hold(mask=sel)
        self.ball.park_ball(mask=sel)

    def launch(self, pos, vel, spin=None, mask=None) -> None:
        self.ball.launch(pos, vel, spin, mask)

    def arm_q(self) -> np.ndarray:
        return self.d.qpos.numpy()[:, self._qadr].astype(float)

    def arm_qd(self) -> np.ndarray:
        return self.d.qvel.numpy()[:, self._dadr].astype(float)

    def blade(self):
        """(pos (n, 3), quat (n, 4) wxyz) in the table frame."""
        return self.blade_p.numpy().astype(float), self.blade_q.numpy().astype(float)

    # --- time ------------------------------------------------------------------------------
    def _blade(self):
        wp.launch(_blade_k, self.n, inputs=[self._site, self._A, self._b, self.d.site_xpos, self.d.site_xquat,
                                            self.blade_p, self.blade_q, self.prev_p, self.prev_q])

    def _tick_body(self):
        n = self.n
        wp.launch(_cmd, n, inputs=[self.q_cmd, self._lo, self._hi, self.cap / self.rate, self._act, self.d.ctrl, self.clipped])
        for _ in range(self.substeps):
            self.mjw.step(self.m, self.d)
        self.mjw.kinematics(self.m, self.d)  # (site poses at the tick's end state, as the twin's FK of measured joints)
        self._blade()
        # the ball scene catches up with the paddle interpolated from the last tick's blade (RallyTwin.tick)
        for k in range(self.chunks):
            a = min(1.0, (k + 1) * CHUNK * self.rate)
            wp.launch(_interp, n, inputs=[self.prev_p, self.blade_p, a, self.interp_p])
            if PADDLE_STEP_FIX:
                wp.launch(_interp_q, n, inputs=[self.prev_q, self.blade_q, a, self.interp_q])
            self.ball._launch_set_paddle(self.interp_p, self.interp_q if PADDLE_STEP_FIX else self.blade_q, self.use)
            for _ in range(round(CHUNK / pps.DT)):
                self.ball._substep()
        if not (PADDLE_STEP_FIX and self.chunks > 0):  # (the last chunk put the blade there already)
            self.ball._launch_set_paddle(self.blade_p, self.blade_q, self.use)

    def _warm(self):
        self._tick_body()
        wp.synchronize()

    def tick(self, q_cmd) -> None:
        """One servo tick for every world: targets (n, 7) (numpy or a wp array of that shape)."""
        if isinstance(q_cmd, wp.array):
            wp.copy(self.q_cmd, q_cmd)
        else:
            self.q_cmd.assign(np.asarray(q_cmd, np.float32))
        if not self.graph:
            return self._tick_body()
        if self._graph is None:
            with wp.ScopedCapture() as cap:
                self._tick_body()
            self._graph = cap.graph
        wp.capture_launch(self._graph)
