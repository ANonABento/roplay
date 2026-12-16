"""Ping pong twin: ball, table, net and a paddle, in MuJoCo (spec v3 section 8, v4 deltas in
docs/research/ping_pong.md).

A scene of its own beside the G2 twin: a 2.7 g ball needs a 0.5 ms step and its own contact
tuning, which the robot's model doesn't want. The paddle is a mocap body; whoever owns the arm
(roplay.rally.twin) puts it where the arm's flange FK says, every servo tick.

Frame = the table frame (roplay.rally.geometry): origin at the centre of the playing surface,
+x from the robot toward the human, +y the robot's left, +z up. The floor is at z = -0.76.

    sc = PingPongScene()
    sc.launch(pos, vel)                 # ball
    sc.set_paddle(pos, R)               # blade centre + rotation (columns: normal, handle-perp, handle)
    sc.step(0.01)                       # 20 substeps
    sc.ball_pos(), sc.ball_vel(), sc.touches  # contacts since the last clear_touches()
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import mujoco
import numpy as np

TABLE_L, TABLE_W, TABLE_H = 2.74, 1.525, 0.76
NET_H, NET_OVERHANG = 0.1525, 0.1525
BALL_R, BALL_M = 0.020, 0.0027
BALL_I = 2.0 / 3.0 * BALL_M * BALL_R**2  # hollow shell
RHO, CD = 1.225, 0.47
DT = 0.0005  # 2 kHz
BLADE = (0.155, 0.155, 0.012)  # x = across, y = along the handle axis, z = thickness (normal)
HANDLE = (0.030, 0.100, 0.024)

# Contact: direct (negative) solref = -stiffness -damping, tuned so a 30 cm drop on the table
# bounces to ~23 cm (ITTF 2.1.3) and the paddle's rubber gives e ~ 0.8 at a few m/s.
TABLE_SOLREF = "-200000 -25"
PADDLE_SOLREF = "-200000 -20"
# Spin: Magnus acceleration a = K_MAGNUS (w x v) (w rad/s, v m/s). 0.5 C_L rho A r / m with C_L ~ 0.6:
# 150 rad/s of topspin at 6 m/s pulls ~3 m/s^2 down. Approximate -- a twin knob, not a measured number.
K_MAGNUS = 3.4e-3


# contact="published": the ball's contacts follow published models (roplay.rally.ball_physics, sources in
# docs/research/ping_pong_rally.md section 3) instead of the soft defaults:
# - table: a stiff friction constraint (solreffriction: zero stiffness, damping 200), so friction reaches
#   the Coulomb limit or rolling within the ~2 ms contact. The default soft friction moves only ~0.3 m/s
#   of a 4 m/s ball's tangential speed (rigid-ball theory with mu 0.25: ~1.2 m/s) and hardly turns spin
#   into a kick; with it the scene matches the slide-or-roll model within ~0.1 m/s;
# - blade: MuJoCo's contact can't give inverted rubber's elastic grip (the ball's slip comes back
#   reversed: a blocked topspin ball jumps up), so the blade impact is analytic: ball_physics.impact
#   with the paddle's own velocity, on the first touch of either face;
# - air: ball_physics' drag + spin-dependent Magnus (pass air= to change them).
COULOMB_SOLREFFRICTION = "0 -200"


# the robot's paddle handle as the head stereo sees it: inside grip B's white printed sleeve and the gripper
# (12-15 robot frames, data/robot/pp_1215/*_sensors); was bare wood (.55 .4 .25), which is the ball's hue
HANDLE_RGBA = ".85 .85 .82 1"


def _mjcf(contact: str = "soft") -> str:
    hx, hy = TABLE_L / 2, TABLE_W / 2
    srf = f' solreffriction="{COULOMB_SOLREFFRICTION}"' if contact == "published" else ""
    blade_pair = "" if contact == "published" else \
        f'<pair geom1="ball" geom2="blade" solref="{PADDLE_SOLREF}" friction="0.6 0.6 0.005 0.0001 0.0001" condim="3"/>'

    return f"""
<mujoco model="ping_pong">
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="1"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="4 3 0.1" pos="0 0 {-TABLE_H}" rgba=".3 .3 .3 1"/>
    <geom name="table_top" type="box" size="{hx} {hy} 0.0125" pos="0 0 -0.0125" rgba=".05 .2 .45 1"/>
    <geom name="net" type="box" size="0.008 {hy + NET_OVERHANG} {NET_H / 2}" pos="0 0 {NET_H / 2}" rgba="1 1 1 .6"/>
    <body name="ball" pos="0 0 1">
      <freejoint name="ball"/>
      <geom name="ball" type="sphere" size="{BALL_R}" mass="{BALL_M}" rgba="1 .55 .1 1"/>
      <inertial pos="0 0 0" mass="{BALL_M}" diaginertia="{BALL_I} {BALL_I} {BALL_I}"/>
    </body>
    <body name="paddle" mocap="true" pos="-1.6 0 0.3">
      <geom name="blade" type="box" size="{BLADE[0] / 2} {BLADE[1] / 2} {BLADE[2] / 2}" rgba=".7 .05 .05 1"/>
      <geom name="handle" type="box" size="{HANDLE[0] / 2} {HANDLE[1] / 2} {HANDLE[2] / 2}"
            pos="0 {-(BLADE[1] + HANDLE[1]) / 2} 0" rgba="{HANDLE_RGBA}"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="ball" geom2="table_top" solref="{TABLE_SOLREF}"{srf} friction="0.25 0.25 0.005 0.0001 0.0001" condim="3"/>
    <pair geom1="ball" geom2="net" solref="-200000 -600" condim="3"/>
    {blade_pair}
    <pair geom1="ball" geom2="handle" solref="-20000 -4" condim="3"/>
    <pair geom1="ball" geom2="floor" solref="-20000 -4" condim="3"/>
  </contact>
</mujoco>"""


class PingPongScene:
    def __init__(self, contact: str = "soft", air=None):
        """contact: "soft" (default: every result before 12-03) or "published" (see above).
        air: a roplay.rally.ball_physics.BallParams for drag / Magnus / spin decay and, in "published", the
        blade's rubber; None: soft -> the scene's own CD + K_MAGNUS as before, published -> BallParams()."""
        assert contact in ("soft", "published"), contact
        if contact == "published" and air is None:
            from roplay.rally.ball_physics import BallParams

            air = BallParams()
        self.contact, self.air = contact, air
        self._paddle_prev = None  # (pos, time) of the blade's last new pose
        self._paddle_v, self._paddle_w = np.zeros(3), np.zeros(3)  # its velocity since (published contact)
        self._in_blade = False
        self.m = mujoco.MjModel.from_xml_string(_mjcf(contact))
        self.d = mujoco.MjData(self.m)
        self._ball = self.m.body("ball").id
        self._jq = self.m.jnt_qposadr[self.m.joint("ball").id]
        self._jv = self.m.jnt_dofadr[self.m.joint("ball").id]
        self._mocap = self.m.body_mocapid[self.m.body("paddle").id]
        self._names = {self.m.geom(i).name: i for i in range(self.m.ngeom)}
        self._ball_geom = self._names["ball"]
        self._drag_k = 0.5 * RHO * CD * math.pi * BALL_R**2
        self.touches: List[Tuple[float, str]] = []  # (time, geom) of each new ball contact
        self._touching: set = set()
        mujoco.mj_forward(self.m, self.d)

    # --- ball -------------------------------------------------------------------
    def launch(self, pos, vel, spin=None) -> None:
        """spin: angular velocity (rad/s, table frame); topspin on a ball flying along v_h is
        +|w| (z x v_h / |v_h|), backspin the opposite, sidespin about z."""
        self.d.qpos[self._jq:self._jq + 3] = pos
        self.d.qpos[self._jq + 3:self._jq + 7] = [1, 0, 0, 0]
        self.d.qvel[self._jv:self._jv + 3] = vel
        self.d.qvel[self._jv + 3:self._jv + 6] = 0 if spin is None else spin
        self._touching = set()
        mujoco.mj_forward(self.m, self.d)

    def park_ball(self) -> None:
        """Out of play: under the table, at rest."""
        self.launch([0.0, 0.0, -0.5], [0.0, 0.0, 0.0])

    def ball_pos(self) -> np.ndarray:
        return self.d.qpos[self._jq:self._jq + 3].copy()

    def ball_vel(self) -> np.ndarray:
        return self.d.qvel[self._jv:self._jv + 3].copy()

    def ball_spin(self) -> np.ndarray:
        """Angular velocity (rad/s) in the table (world) frame."""
        R = self.d.xmat[self._ball].reshape(3, 3)
        return R @ self.d.qvel[self._jv + 3:self._jv + 6]  # a free joint's angular velocity is in the body frame

    def set_table(self, damping: float = 25.0, friction: float = 0.25) -> None:
        """Vary the table (a twin knob): contact damping (higher: a lower bounce) and grip (how much a
        spinning ball kicks)."""
        for i in range(self.m.npair):
            if {self.m.pair_geom1[i], self.m.pair_geom2[i]} == {self._ball_geom, self._names["table_top"]}:
                self.m.pair_solref[i] = [-200000.0, -damping]
                self.m.pair_friction[i][:2] = friction
    # --- paddle -------------------------------------------------------------------
    def set_paddle(self, pos, R: Optional[np.ndarray] = None) -> None:
        """Blade centre and rotation; R's columns are the blade's x (across), y (handle axis, the
        handle is on -y) and z (face normal) in the table frame."""
        pos = np.asarray(pos, float)
        R_old = np.zeros(9)
        mujoco.mju_quat2Mat(R_old, self.d.mocap_quat[self._mocap])
        if self._paddle_prev is not None and self.now() > self._paddle_prev[1] + 1e-9:
            # the blade's velocity since its last pose (published contact uses it at impact)
            dt = self.now() - self._paddle_prev[1]
            self._paddle_v = (pos - self._paddle_prev[0]) / dt
            if R is not None:
                dR = np.asarray(R, float) @ R_old.reshape(3, 3).T
                ang = math.acos(float(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
                axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
                nrm = np.linalg.norm(axis)
                self._paddle_w = axis / nrm * ang / dt if nrm > 1e-12 else np.zeros(3)
            self._paddle_prev = (pos.copy(), self.now())
        else:  # first pose, or a re-pose at the same instant: the next move is measured from here
            self._paddle_prev = (pos.copy(), self.now())
        self.d.mocap_pos[self._mocap] = pos
        if R is not None:
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
            self.d.mocap_quat[self._mocap] = q

    def hold_paddle(self) -> None:
        """The blade is at rest (its velocity for the published contact: zero)."""
        self._paddle_v, self._paddle_w = np.zeros(3), np.zeros(3)

    # --- time -------------------------------------------------------------------------
    def now(self) -> float:
        return float(self.d.time)

    def step(self, dt: float) -> None:
        for _ in range(max(1, round(dt / DT))):
            v = self.ball_vel()
            w = self.ball_spin()
            if self.air is None:
                self.d.xfrc_applied[self._ball, :3] = -self._drag_k * np.linalg.norm(v) * v + BALL_M * K_MAGNUS * np.cross(w, v)
            else:
                from roplay.rally.ball_physics import accel

                a = accel(v[None], w[None], self.air)[0] + np.array([0.0, 0.0, 9.81])  # MuJoCo adds gravity itself
                self.d.xfrc_applied[self._ball, :3] = BALL_M * a
                self.d.xfrc_applied[self._ball, 3:] = -BALL_I * self.air.spin_decay * w
            mujoco.mj_step(self.m, self.d)
            if self.contact == "published":
                self._blade_impact()
            self._note_contacts()

    def _blade_impact(self) -> None:
        """Published contact: the ball against either face of the blade (box), analytic (ball_physics.impact
        with the blade's own velocity at that point, from its motion since the last substep)."""
        from roplay.rally.ball_physics import paddle_hit_moving

        pos = self.d.mocap_pos[self._mocap].copy()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.d.mocap_quat[self._mocap])
        R = R.reshape(3, 3)
        p = self.ball_pos()
        local = R.T @ (p - pos)
        inside = abs(local[0]) <= BLADE[0] / 2 and abs(local[1]) <= BLADE[1] / 2 and abs(local[2]) <= BLADE[2] / 2 + BALL_R
        if not inside:
            self._in_blade = False
            return
        side = 1.0 if local[2] >= 0 else -1.0
        n = side * R[:, 2]
        contact = pos + R @ np.array([local[0], local[1], side * BLADE[2] / 2])
        u = self._paddle_v + np.cross(self._paddle_w, contact - pos)  # the blade's velocity at the contact point
        v, w = self.ball_vel(), self.ball_spin()
        if float(np.dot(v - u, n)) >= 0:  # already leaving the face
            return
        v2, w2 = paddle_hit_moving(v, w, n, u, self.air)
        # out of the face, then the new velocity / spin (a free joint's angular velocity is in the body frame)
        p_out = pos + R @ np.array([local[0], local[1], side * (BLADE[2] / 2 + BALL_R + 1e-4)])
        self.d.qpos[self._jq:self._jq + 3] = p_out
        self.d.qvel[self._jv:self._jv + 3] = v2
        Rb = self.d.xmat[self._ball].reshape(3, 3)
        self.d.qvel[self._jv + 3:self._jv + 6] = Rb.T @ w2
        mujoco.mj_forward(self.m, self.d)
        if not self._in_blade:
            self.touches.append((self.now(), "blade"))
        self._in_blade = True

    def clear_touches(self) -> None:
        self.touches = []

    def _note_contacts(self) -> None:
        now = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.dist > 0.001:
                continue
            if c.geom1 == self._ball_geom or c.geom2 == self._ball_geom:
                other = c.geom2 if c.geom1 == self._ball_geom else c.geom1
                now.add(self.m.geom(other).name)
        for g in now - self._touching:
            self.touches.append((self.now(), g))
        self._touching = now
