"""Feedforward for a soft (impedance) joint controller: what position to command so the arm actually
follows a fast planned path.

The arm's joints are position-controlled with the vendor's impedance gains (stiffness kp, damping kv
-- profile `arms.*.impedance_kp/kv`): tau = kp (q_cmd - q) - kv qdot. At swing speed that lags and
sags by tenths of a radian. Commanding q_cmd = q_des + tau_needed / kp, where tau_needed is the
inverse dynamics of the planned motion (mass, gravity, Coriolis, the joint damping), puts the arm on
the planned path. Nothing about the controller or its limits changes -- only what is commanded.

`TwinFeedforward` uses the twin's own model. On the robot the same needs the controller identified
(gains, friction, gravity compensation): a Robot-day item.
"""

from __future__ import annotations

from typing import Dict, Sequence

import mujoco
import numpy as np


class TwinFeedforward:
    def __init__(self, m: mujoco.MjModel, d_live: mujoco.MjData, joints: Sequence[str]):
        self.m, self.live = m, d_live
        self.d = mujoco.MjData(m)
        self.joints = list(joints)
        self.qadr = [m.jnt_qposadr[m.joint(j).id] for j in joints]
        self.dadr = [m.jnt_dofadr[m.joint(j).id] for j in joints]
        acts = {m.actuator(i).name: i for i in range(m.nu)}
        self.kp = np.array([m.actuator_gainprm[acts[j]][0] for j in joints])
        self.kv = np.array([-m.actuator_biasprm[acts[j]][2] for j in joints])  # a D term in the controller

    def __call__(self, q: Dict[str, float], qd: Dict[str, float], qdd: Dict[str, float]) -> Dict[str, float]:
        d = self.d
        d.qpos[:] = self.live.qpos
        d.qvel[:] = 0.0
        d.qacc[:] = 0.0
        for j, a, v in zip(self.joints, self.qadr, self.dadr, strict=True):
            d.qpos[a] = q[j]
            d.qvel[v] = qd[j]
            d.qacc[v] = qdd[j]
        mujoco.mj_inverse(self.m, d)
        tau = d.qfrc_inverse[self.dadr]
        # the actuator gives kp (cmd - q) - kv qdot: command so that equals the torque the motion needs
        return {j: q[j] + (t + kv * qd[j]) / k for j, t, k, kv in zip(self.joints, tau, self.kp, self.kv, strict=True)}


def derivs(fn, t: float, names, h: float = 0.004):
    """(q, qdot, qddot) of a planned path q = fn(t) by central differences."""
    a, b, c = fn(t - h), fn(t), fn(t + h)
    qd = {j: (c[j] - a[j]) / (2 * h) for j in names}
    qdd = {j: (c[j] - 2 * b[j] + a[j]) / (h * h) for j in names}
    return b, qd, qdd
