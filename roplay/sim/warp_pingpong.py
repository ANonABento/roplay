"""The ping pong ball scene (roplay.sim.ping_pong_scene) as N parallel worlds on the GPU (MuJoCo Warp).

Same MJCF, same 2 kHz step, same per-substep air force (soft: drag + K_MAGNUS; published:
ball_physics.accel + spin decay) and, for contact="published", the same analytic blade impact
(ball_physics.paddle_hit_moving with the blade's velocity from its last two poses). Touch events
(ball x table / net / blade / handle / floor) are logged per world on the device. The CPU
PingPongScene stays the reference (scripts/warp/bench_pingpong.py checks this one against it).

    env = WarpPingPong(n=1024, contact="published")
    env.launch(pos, vel, spin)                     # (n, 3) each, numpy or wp; mask= for some worlds
    env.set_paddle(pos, quat)                      # (n, 3), (n, 4) wxyz: blade centre + rotation
    env.step(0.002)                                # 4 substeps, every world
    env.ball_pos(), env.ball_vel(), env.ball_spin()
    env.touches()                                  # per world [(time, geom name), ...] since the last launch

Offline only (MuJoCo Warp runs float32; the CPU twin is float64).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import mujoco
import numpy as np
import warp as wp

from roplay.sim import ping_pong_scene as pps

MAX_EVENTS = 16  # touch events kept per world per launch
GEOMS = ("floor", "table_top", "net", "ball", "blade", "handle")
_TOUCH_DIST = 0.001  # as PingPongScene._note_contacts


@wp.struct
class AirPrm:
    soft: int
    drag_k: float  # soft: 0.5 rho cd A
    k_magnus: float  # soft
    ball_m: float
    ball_i: float
    kd: float  # published: ball_physics accel
    cm0: float
    cm_slope: float
    rho_vol_over_m: float
    spin_decay: float
    radius: float
    inertia_k: float
    paddle_e0: float
    paddle_e_slope: float
    paddle_et0: float
    paddle_et_slope: float


@wp.func
def _quat_mat(q: wp.quat) -> wp.mat33:
    # q stored (w, x, y, z) as MuJoCo / mjwarp
    a, b, c, d = q[0], q[1], q[2], q[3]
    return wp.mat33(a * a + b * b - c * c - d * d, 2.0 * (b * c - a * d), 2.0 * (b * d + a * c),
                    2.0 * (b * c + a * d), a * a - b * b + c * c - d * d, 2.0 * (c * d - a * b),
                    2.0 * (b * d - a * c), 2.0 * (c * d + a * b), a * a - b * b - c * c + d * d)


@wp.func
def _spin_world(xmat: wp.mat33, qvel: wp.array2d[float], w: int, jv: int) -> wp.vec3:
    return xmat @ wp.vec3(qvel[w, jv + 3], qvel[w, jv + 4], qvel[w, jv + 5])


@wp.kernel
def _air(prm: AirPrm, ball: int, jv: int, active: wp.array[int], qvel: wp.array2d[float],
         xquat: wp.array2d[wp.quat], xfrc: wp.array2d[wp.spatial_vector]):
    w = wp.tid()
    if active[w] == 0:
        xfrc[w, ball] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return
    v = wp.vec3(qvel[w, jv], qvel[w, jv + 1], qvel[w, jv + 2])
    om = _spin_world(_quat_mat(xquat[w, ball]), qvel, w, jv)
    sp = wp.length(v)
    if prm.soft != 0:
        f = -prm.drag_k * sp * v + prm.ball_m * prm.k_magnus * wp.cross(om, v)
        xfrc[w, ball] = wp.spatial_vector(f[0], f[1], f[2], 0.0, 0.0, 0.0)
    else:
        cm = wp.max(0.0, prm.cm0 + prm.cm_slope * wp.length(om))
        a = -prm.kd * sp * v + cm * prm.rho_vol_over_m * wp.cross(om, v)  # (gravity: MuJoCo's own)
        f = prm.ball_m * a
        t = -prm.ball_i * prm.spin_decay * om
        xfrc[w, ball] = wp.spatial_vector(f[0], f[1], f[2], t[0], t[1], t[2])


@wp.kernel
def _set_paddle(pos: wp.array[wp.vec3], quat: wp.array[wp.quat], use: wp.array[int], time: wp.array[float],
                mocap_pos: wp.array2d[wp.vec3], mocap_quat: wp.array2d[wp.quat],
                prev_pos: wp.array[wp.vec3], prev_t: wp.array[float], pv: wp.array[wp.vec3], pw: wp.array[wp.vec3]):
    """PingPongScene.set_paddle: the blade's velocity since its last new pose (a re-pose at the same
    instant only moves the reference)."""
    w = wp.tid()
    if use[w] == 0:
        return
    p = pos[w]
    q = quat[w]
    now = time[w]
    if prev_t[w] > -1.0e8 and now > prev_t[w] + 1.0e-9:
        dt = now - prev_t[w]
        pv[w] = (p - prev_pos[w]) / dt
        Rn = _quat_mat(q)
        Ro = _quat_mat(mocap_quat[w, 0])
        dR = Rn @ wp.transpose(Ro)
        c = wp.clamp((dR[0, 0] + dR[1, 1] + dR[2, 2] - 1.0) * 0.5, -1.0, 1.0)
        ang = wp.acos(c)
        axis = wp.vec3(dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1])
        nrm = wp.length(axis)
        if nrm > 1.0e-12:
            pw[w] = axis / nrm * ang / dt
        else:
            pw[w] = wp.vec3(0.0, 0.0, 0.0)
    prev_pos[w] = p
    prev_t[w] = now
    mocap_pos[w, 0] = p
    mocap_quat[w, 0] = q


@wp.func
def _push_event(w: int, t: float, g: int, x: float, ev_n: wp.array[int], ev_t: wp.array2d[float],
                ev_g: wp.array2d[int], ev_x: wp.array2d[wp.vec3], p: wp.vec3):
    k = ev_n[w]
    if k < ev_t.shape[1]:
        ev_t[w, k] = t
        ev_g[w, k] = g
        ev_x[w, k] = p
    ev_n[w] = k + 1


@wp.kernel
def _blade_impact(prm: AirPrm, ball: int, jq: int, jv: int, blade_half: wp.vec3, blade_geom: int,
                  active: wp.array[int], time: wp.array[float], qpos: wp.array2d[float], qvel: wp.array2d[float],
                  xquat: wp.array2d[wp.quat], mocap_pos: wp.array2d[wp.vec3], mocap_quat: wp.array2d[wp.quat],
                  pv: wp.array[wp.vec3], pw: wp.array[wp.vec3], in_blade: wp.array[int],
                  ev_n: wp.array[int], ev_t: wp.array2d[float], ev_g: wp.array2d[int], ev_x: wp.array2d[wp.vec3]):
    """PingPongScene._blade_impact (contact="published"): ball_physics.impact with the rubber's elastic grip."""
    w = wp.tid()
    if active[w] == 0:
        return
    pos = mocap_pos[w, 0]
    R = _quat_mat(mocap_quat[w, 0])
    p = wp.vec3(qpos[w, jq], qpos[w, jq + 1], qpos[w, jq + 2])
    local = wp.transpose(R) @ (p - pos)
    inside = wp.abs(local[0]) <= blade_half[0] and wp.abs(local[1]) <= blade_half[1] and \
        wp.abs(local[2]) <= blade_half[2] + prm.radius
    if not inside:
        in_blade[w] = 0
        return
    side = 1.0
    if local[2] < 0.0:
        side = -1.0
    n = side * wp.vec3(R[0, 2], R[1, 2], R[2, 2])
    contact = pos + R @ wp.vec3(local[0], local[1], side * blade_half[2])
    u = pv[w] + wp.cross(pw[w], contact - pos)
    v = wp.vec3(qvel[w, jv], qvel[w, jv + 1], qvel[w, jv + 2])
    Rb = _quat_mat(xquat[w, ball])
    om = _spin_world(Rb, qvel, w, jv)
    if wp.dot(v - u, n) >= 0.0:
        return
    # ball_physics.impact(v, w, n, paddle_e0, paddle_e_slope, surface_v=u, et0=..., et_slope=...)
    vr = v - u
    vn = wp.dot(vr, n)
    e_eff = wp.clamp(prm.paddle_e0 - prm.paddle_e_slope * wp.abs(vn), 0.3, 1.0)
    vt = vr - vn * n
    slip = vt + wp.cross(om, -prm.radius * n)
    slip_n = wp.length(slip)
    k = prm.inertia_k
    roll_frac = k / (1.0 + k)
    et = wp.clamp(prm.paddle_et0 - prm.paddle_et_slope * slip_n, 0.0, 1.0)
    jt = (1.0 + et) * roll_frac * slip_n
    dvt = -jt * slip / wp.max(slip_n, 1.0e-9)
    v2 = vt + dvt - e_eff * vn * n + u
    om2 = om + wp.cross(-n, dvt) / (k * prm.radius)
    p_out = pos + R @ wp.vec3(local[0], local[1], side * (blade_half[2] + prm.radius + 1.0e-4))
    qpos[w, jq] = p_out[0]
    qpos[w, jq + 1] = p_out[1]
    qpos[w, jq + 2] = p_out[2]
    qvel[w, jv] = v2[0]
    qvel[w, jv + 1] = v2[1]
    qvel[w, jv + 2] = v2[2]
    wl = wp.transpose(Rb) @ om2
    qvel[w, jv + 3] = wl[0]
    qvel[w, jv + 4] = wl[1]
    qvel[w, jv + 5] = wl[2]
    if in_blade[w] == 0:
        _push_event(w, time[w], blade_geom, p_out[0], ev_n, ev_t, ev_g, ev_x, p_out)
    in_blade[w] = 1


@wp.kernel
def _contacts(ball_geom: int, ncon: wp.array[int], dist: wp.array[float], geom: wp.array[wp.vec2i],
              worldid: wp.array[int], now_mask: wp.array[int]):
    i = wp.tid()
    if i >= ncon[0]:
        return
    if dist[i] > 0.001:
        return
    g = geom[i]
    other = int(-1)
    if g[0] == ball_geom:
        other = g[1]
    elif g[1] == ball_geom:
        other = g[0]
    if other < 0:
        return
    wp.atomic_or(now_mask, worldid[i], 1 << other)


@wp.kernel
def _touch_events(ngeom: int, active: wp.array[int], time: wp.array[float], qpos: wp.array2d[float], jq: int,
                  now_mask: wp.array[int], touching: wp.array[int],
                  ev_n: wp.array[int], ev_t: wp.array2d[float], ev_g: wp.array2d[int], ev_x: wp.array2d[wp.vec3]):
    w = wp.tid()
    now = now_mask[w]
    now_mask[w] = 0
    if active[w] == 0:
        touching[w] = now
        return
    new = now & ~touching[w]
    touching[w] = now
    if new == 0:
        return
    p = wp.vec3(qpos[w, jq], qpos[w, jq + 1], qpos[w, jq + 2])
    for g in range(ngeom):
        if (new >> g) & 1:
            _push_event(w, time[w], g, p[0], ev_n, ev_t, ev_g, ev_x, p)


@wp.kernel
def _launch(mask: wp.array[int], pos: wp.array[wp.vec3], vel: wp.array[wp.vec3], spin: wp.array[wp.vec3], jq: int, jv: int,
            qpos: wp.array2d[float], qvel: wp.array2d[float], touching: wp.array[int], in_blade: wp.array[int],
            ev_n: wp.array[int], active: wp.array[int]):
    w = wp.tid()
    if mask[w] == 0:
        return
    p = pos[w]
    v = vel[w]
    s = spin[w]
    qpos[w, jq] = p[0]
    qpos[w, jq + 1] = p[1]
    qpos[w, jq + 2] = p[2]
    qpos[w, jq + 3] = 1.0
    qpos[w, jq + 4] = 0.0
    qpos[w, jq + 5] = 0.0
    qpos[w, jq + 6] = 0.0
    qvel[w, jv] = v[0]
    qvel[w, jv + 1] = v[1]
    qvel[w, jv + 2] = v[2]
    # identity orientation at launch: the body-frame spin is the world one
    qvel[w, jv + 3] = s[0]
    qvel[w, jv + 4] = s[1]
    qvel[w, jv + 5] = s[2]
    touching[w] = 0
    in_blade[w] = 0
    ev_n[w] = 0
    active[w] = 1


class WarpPingPong:
    """N ball scenes on the GPU. contact / air as PingPongScene."""

    def __init__(self, n: int, contact: str = "soft", air=None, device: Optional[str] = None,
                 nconmax: Optional[int] = None, njmax: Optional[int] = None, graph: bool = True):
        import mujoco_warp as mjw

        assert contact in ("soft", "published"), contact
        if contact == "published" and air is None:
            from roplay.rally.ball_physics import BallParams

            air = BallParams()
        self.n, self.contact, self.air = n, contact, air
        self.mjw = mjw
        self.device = wp.get_device(device)
        self.mjm = mujoco.MjModel.from_xml_string(pps._mjcf(contact))
        mjd = mujoco.MjData(self.mjm)
        mujoco.mj_forward(self.mjm, mjd)
        m = self.mjm
        self._ball = m.body("ball").id
        self._jq = int(m.jnt_qposadr[m.joint("ball").id])
        self._jv = int(m.jnt_dofadr[m.joint("ball").id])
        self._names = [m.geom(i).name for i in range(m.ngeom)]
        self._ball_geom = self._names.index("ball")
        self._blade_geom = self._names.index("blade")
        assert m.ngeom <= 31
        with wp.ScopedDevice(self.device):
            self.m = mjw.put_model(m)
            # a ball touches at most ~2 things at once; a few contacts per world is plenty
            self.d = mjw.make_data(m, nworld=n, nconmax=nconmax or 8, njmax=njmax or 32)
            self.prm = self._prm()
            z3 = lambda: wp.zeros(n, dtype=wp.vec3)  # noqa: E731
            self.active = wp.zeros(n, dtype=int)
            self.prev_pos, self.pv, self.pw = z3(), z3(), z3()
            self.prev_t = wp.full(n, -1.0e9, dtype=float)
            self.in_blade = wp.zeros(n, dtype=int)
            self.touching = wp.zeros(n, dtype=int)
            self.now_mask = wp.zeros(n, dtype=int)
            self.ev_n = wp.zeros(n, dtype=int)
            self.ev_t = wp.zeros((n, MAX_EVENTS), dtype=float)
            self.ev_g = wp.zeros((n, MAX_EVENTS), dtype=int)
            self.ev_x = wp.zeros((n, MAX_EVENTS), dtype=wp.vec3)
            # staging for set_paddle / launch
            self._pp, self._pq = z3(), wp.zeros(n, dtype=wp.quat)
            self._puse = wp.ones(n, dtype=int)
            self._lmask, self._lp, self._lv, self._lw = wp.zeros(n, dtype=int), z3(), z3(), z3()
        self._graphs: dict = {}
        self.graph = graph and self.device.is_cuda
        # the scene's start: paddle where the MJCF has it, ball parked
        self._warm()
        q0 = np.tile(mjd.mocap_quat[0], (n, 1))
        self.set_paddle(np.tile(mjd.mocap_pos[0], (n, 1)), q0)
        self.park_ball()

    def _prm(self) -> AirPrm:
        p = AirPrm()
        a = self.air
        p.soft = 1 if self.contact == "soft" and a is None else 0
        p.drag_k = 0.5 * pps.RHO * pps.CD * math.pi * pps.BALL_R ** 2
        p.k_magnus = pps.K_MAGNUS
        p.ball_m, p.ball_i, p.radius = pps.BALL_M, pps.BALL_I, pps.BALL_R
        if a is not None:
            p.kd, p.cm0, p.cm_slope = a.kd, a.cm0, a.cm_slope
            p.rho_vol_over_m = a.rho_air * a.volume / a.mass
            p.spin_decay, p.inertia_k = a.spin_decay, a.inertia_k
            p.paddle_e0, p.paddle_e_slope, p.paddle_et0, p.paddle_et_slope = a.paddle_e0, a.paddle_e_slope, a.paddle_et0, a.paddle_et_slope
            p.radius = a.radius
        else:
            p.kd = p.cm0 = p.cm_slope = p.rho_vol_over_m = p.spin_decay = 0.0
            p.inertia_k = 2.0 / 3.0
            p.paddle_e0 = p.paddle_e_slope = p.paddle_et0 = p.paddle_et_slope = 0.0
        return p

    # --- ball ------------------------------------------------------------------------------
    def launch(self, pos, vel, spin=None, mask=None) -> None:
        n = self.n
        spin = np.zeros((n, 3)) if spin is None else spin
        for dst, src in ((self._lp, pos), (self._lv, vel), (self._lw, spin)):
            self._put(dst, src, wp.vec3)
        self._put(self._lmask, np.ones(n, np.int32) if mask is None else np.asarray(mask, np.int32), int)
        wp.launch(_launch, n, inputs=[self._lmask, self._lp, self._lv, self._lw, self._jq, self._jv, self.d.qpos,
                                      self.d.qvel, self.touching, self.in_blade, self.ev_n, self.active], device=self.device)
        self.mjw.kinematics(self.m, self.d)  # (xmat for the spin, as the CPU's mj_forward)

    def park_ball(self, mask=None) -> None:
        z = np.zeros((self.n, 3))
        p = z.copy()
        p[:, 2] = -0.5
        self.launch(p, z, z, mask)
        m = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        a = self.active.numpy()
        a[m] = 0
        self.active.assign(a)

    def _put(self, dst, src, dtype):
        if isinstance(src, wp.array):
            wp.copy(dst, src)
        else:
            dst.assign(np.ascontiguousarray(np.asarray(src, np.float32 if dtype is not int else np.int32)))

    def ball_pos(self) -> np.ndarray:
        return self.d.qpos.numpy()[:, self._jq:self._jq + 3].astype(float)

    def ball_vel(self) -> np.ndarray:
        return self.d.qvel.numpy()[:, self._jv:self._jv + 3].astype(float)

    def ball_spin(self) -> np.ndarray:
        q = self.d.xquat.numpy()[:, self._ball].astype(float)
        R = np.empty((self.n, 9))
        for i in range(self.n):
            mujoco.mju_quat2Mat(R[i], q[i])
        R = R.reshape(-1, 3, 3)
        return np.einsum("nij,nj->ni", R, self.d.qvel.numpy()[:, self._jv + 3:self._jv + 6]).astype(float)

    def now(self) -> np.ndarray:
        return self.d.time.numpy().astype(float)

    # --- paddle ----------------------------------------------------------------------------
    def set_paddle(self, pos, quat, use=None) -> None:
        """pos (n, 3), quat (n, 4) wxyz (numpy or wp arrays); use: (n,) 0/1 which worlds take it."""
        self._put(self._pp, pos, wp.vec3)
        self._put(self._pq, quat, wp.quat)
        if use is not None:
            self._put(self._puse, use, int)
        self._launch_set_paddle(self._pp, self._pq, self._puse)
        if use is not None:
            self._puse.fill_(1)

    def hold(self, mask=None) -> None:
        """PingPongScene.hold_paddle: the blade at rest (zero velocity, published contact), all or `mask` worlds."""
        sel = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool)
        for a in (self.pv, self.pw):
            v = a.numpy()
            v[sel] = 0
            a.assign(v)

    def _launch_set_paddle(self, pos, quat, use):
        wp.launch(_set_paddle, self.n, inputs=[pos, quat, use, self.d.time, self.d.mocap_pos, self.d.mocap_quat,
                                               self.prev_pos, self.prev_t, self.pv, self.pw], device=self.device)

    # --- time ------------------------------------------------------------------------------
    def _substep(self) -> None:
        n, d = self.n, self.d
        wp.launch(_air, n, inputs=[self.prm, self._ball, self._jv, self.active, d.qvel, d.xquat, d.xfrc_applied], device=self.device)
        self.mjw.step(self.m, d)
        if self.contact == "published":
            bh = wp.vec3(pps.BLADE[0] / 2, pps.BLADE[1] / 2, pps.BLADE[2] / 2)
            wp.launch(_blade_impact, n, inputs=[self.prm, self._ball, self._jq, self._jv, bh, self._blade_geom, self.active,
                                                d.time, d.qpos, d.qvel, d.xquat, d.mocap_pos, d.mocap_quat, self.pv, self.pw,
                                                self.in_blade, self.ev_n, self.ev_t, self.ev_g, self.ev_x], device=self.device)
        wp.launch(_contacts, d.naconmax, inputs=[self._ball_geom, d.nacon, d.contact.dist, d.contact.geom, d.contact.worldid,
                                                 self.now_mask], device=self.device)
        wp.launch(_touch_events, n, inputs=[self.mjm.ngeom, self.active, d.time, d.qpos, self._jq, self.now_mask, self.touching,
                                            self.ev_n, self.ev_t, self.ev_g, self.ev_x], device=self.device)

    def step(self, dt: float) -> None:
        k = max(1, round(dt / pps.DT))
        if not self.graph:
            for _ in range(k):
                self._substep()
            return
        g = self._graphs.get(k)
        if g is None:
            with wp.ScopedCapture(device=self.device) as cap:
                for _ in range(k):
                    self._substep()
            g = self._graphs[k] = cap.graph
        wp.capture_launch(g)

    def step_with_paddle(self, pos: wp.array, quat: wp.array, use: wp.array, dt: float) -> None:
        """set_paddle from device arrays, then step(dt), as one captured graph (the replay / RL hot path).
        Pass the same array objects every call (the graph keeps their addresses)."""
        k = max(1, round(dt / pps.DT))
        if not self.graph:
            self._launch_set_paddle(pos, quat, use)
            for _ in range(k):
                self._substep()
            return
        key = ("sp", k, pos.ptr, quat.ptr, use.ptr)
        g = self._graphs.get(key)
        if g is None:
            with wp.ScopedCapture(device=self.device) as cap:
                self._launch_set_paddle(pos, quat, use)
                for _ in range(k):
                    self._substep()
            g = self._graphs[key] = cap.graph
        wp.capture_launch(g)

    def _warm(self) -> None:
        """Compile every kernel once (graph capture can't load modules), then back to the start."""
        self._launch_set_paddle(self._pp, self._pq, self._puse)
        self._substep()
        wp.synchronize_device(self.device)
        self.mjw.reset_data(self.m, self.d)
        for a in (self.active, self.prev_pos, self.pv, self.pw, self.in_blade, self.touching, self.now_mask, self.ev_n):
            a.zero_()
        self.prev_t.fill_(-1.0e9)

    # --- events ----------------------------------------------------------------------------
    def touches(self) -> List[List[Tuple[float, str]]]:
        n = self.ev_n.numpy()
        t, g = self.ev_t.numpy(), self.ev_g.numpy()
        return [[(float(t[w, k]), self._names[int(g[w, k])]) for k in range(min(int(n[w]), MAX_EVENTS))] for w in range(self.n)]

    def touch_arrays(self):
        """(count (n,), times (n, E), geom ids (n, E), ball positions (n, E, 3)): the raw event log."""
        return self.ev_n.numpy(), self.ev_t.numpy(), self.ev_g.numpy(), self.ev_x.numpy()

    def clear_touches(self, mask=None) -> None:
        if mask is None:
            self.ev_n.zero_()
        else:
            e = self.ev_n.numpy()
            e[np.asarray(mask, bool)] = 0
            self.ev_n.assign(e)
