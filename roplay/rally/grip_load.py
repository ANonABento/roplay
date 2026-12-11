"""What the gripper must hold on the paddle in a twin rally (run 6, read-only): the wrench at the TCP that keeps the
rigid paddle (+ mount adapter, roplay.rally.mount) moving with the hand -- its inertia and gravity, every servo tick
-- and each ball hit's impulse on the blade, as torques about the gripper's tool axes:

    y  the axis the fingers close along (the pads' normal): the paddle pivoting between the pads -- held by the
       pads' torsional friction only (the weak mode for a friction grip)
    x  the paddle tipping in the fingers' plane -- held by the pads' normal force over the pad length
    z  twist about the approach axis -- held by friction at the handle's half-width (and its flat sides)

Inertial wrench (twin dynamics): the gripper body's 6-D acceleration (MuJoCo's rne post-constraint, gravity
included the accelerometer way), moved to the payload's centre of mass: F = M (a_com - g), tau_tcp = I a + w x I w +
r_com x F. Hit: the ball's momentum change at the blade (published contact, analytic) J = m (v_after - v_before);
the blade receives -J at the contact point; its angular impulse about the TCP, and the peak torque over an
assumed contact time CONTACT_S (half-sine: peak = pi/2 x mean). Twin numbers; the contact time is assumed.

    log = GripLoadLog(tw); ... in on_tick: log.tick(now); log.summary()
"""

from __future__ import annotations

import math
from typing import List

import mujoco
import numpy as np

from roplay.rally import mount as mnt

CONTACT_S = 0.001  # s, assumed ball-on-rubber contact time
BALL_M = 0.0027


class GripLoadLog:
    def __init__(self, tw):
        self.tw = tw
        cfg = tw.cfg
        m = tw.robot.m
        tool = tw.robot.profile.arms[cfg.arm].end_effector
        self.sid = m.site(f"{tool}_tcp").id
        self.bid = int(m.site_bodyid[self.sid])
        R_tool, tcp = mnt.tool_in_blade(cfg)
        M, com_b, I_b = mnt.inertia_about(cfg, np.zeros(3))
        T = R_tool.T  # blade -> tool coords
        self.M = M
        self.com_t = T @ (com_b - tcp)  # in the tool frame, from the TCP
        I_com_b = I_b - M * (com_b @ com_b * np.eye(3) - np.outer(com_b, com_b))
        self.I_t = T @ I_com_b @ T.T
        self.R_tool_b, self.tcp_b = R_tool, tcp
        self.tau_max = np.zeros(3)
        self.f_max = 0.0
        self.tau_play: List[np.ndarray] = []
        self.hits: List[dict] = []
        sc = tw.scene
        orig = sc._blade_impact

        def wrapped():
            v0 = sc.ball_vel().copy()
            n_touch = len(sc.touches)
            was_in = sc._in_blade
            orig()
            v1 = sc.ball_vel()
            if np.linalg.norm(v1 - v0) > 0.5 and (not was_in or len(sc.touches) > n_touch):
                self._hit(v0, v1.copy(), sc.ball_pos().copy())

        sc._blade_impact = wrapped

    def _tool_in_table(self):
        tw = self.tw
        Rb = tw.blade_R  # blade axes in the table frame
        return tw.blade + Rb @ self.tcp_b, Rb @ self.R_tool_b

    def _hit(self, v0, v1, p_ball):
        J = BALL_M * (v1 - v0)  # on the ball; the blade gets -J
        tcp, Rt = self._tool_in_table()
        n = self.tw.blade_R[:, 2]
        side = 1.0 if (p_ball - self.tw.blade) @ n >= 0 else -1.0
        contact = p_ball - side * n * 0.02  # ball centre -> the face (radius 20 mm)
        L = np.cross(contact - tcp, -J)  # angular impulse about the TCP, table frame
        Lt = Rt.T @ L
        self.hits.append({"impulse_Ns": round(float(np.linalg.norm(J)), 5),
                          "ang_impulse_tool_Nms": np.round(Lt, 6).tolist(),
                          "peak_torque_tool_Nm": np.round(Lt / CONTACT_S * math.pi / 2, 3).tolist(),
                          "lever_m": round(float(np.linalg.norm(contact - tcp)), 4)})

    def tick(self, now: float) -> None:
        m, d = self.tw.robot.m, self.tw.robot.d
        mujoco.mj_rnePostConstraint(m, d)
        acc, vel = np.zeros(6), np.zeros(6)
        mujoco.mj_objectAcceleration(m, d, mujoco.mjtObj.mjOBJ_SITE, self.sid, acc, 0)  # [alpha, a - g] at the TCP, world
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, self.sid, vel, 0)
        R = d.site_xmat[self.sid].reshape(3, 3)  # tool axes in the world
        al, a0, w = acc[:3], acc[3:], vel[:3]
        r = R @ self.com_t
        a_com = a0 + np.cross(al, r) + np.cross(w, np.cross(w, r))
        F = self.M * a_com
        I = R @ self.I_t @ R.T
        tau = I @ al + np.cross(w, I @ w) + np.cross(r, F)
        tt = R.T @ tau
        self._tau_last = tt  # run 7: grip_slip.GripSlip reads it
        self.tau_max = np.maximum(self.tau_max, np.abs(tt))
        self.f_max = max(self.f_max, float(np.linalg.norm(F)))
        if self.tw.truths:
            self.tau_play.append(np.abs(tt))

    def summary(self) -> dict:
        P = np.array(self.tau_play) if self.tau_play else np.zeros((1, 3))
        H = self.hits
        hk = lambda k: np.abs(np.array([h[k] for h in H])) if H else np.zeros((1, 3))  # noqa: E731
        return {"payload_kg": round(self.M, 4), "com_tool_m": np.round(self.com_t, 4).tolist(),
                "inertial_tau_max_tool_Nm": np.round(self.tau_max, 3).tolist(),
                "inertial_tau_p99_tool_Nm": np.round(np.percentile(P, 99, axis=0), 3).tolist(),
                "inertial_f_max_N": round(self.f_max, 2), "hits": len(H),
                "hit_ang_impulse_max_tool_Nms": np.round(hk("ang_impulse_tool_Nms").max(0), 6).tolist(),
                "hit_peak_torque_max_tool_Nm": np.round(hk("peak_torque_tool_Nm").max(0), 3).tolist(),
                "hit_peak_torque_med_tool_Nm": np.round(np.median(hk("peak_torque_tool_Nm"), 0), 3).tolist(),
                "hit_impulse_max_Ns": round(max((h["impulse_Ns"] for h in H), default=0.0), 5),
                "hit_lever_med_m": round(float(np.median([h["lever_m"] for h in H])), 4) if H else None,
                "contact_s_assumed": CONTACT_S}

    @staticmethod
    def merge(rows: List[dict]) -> dict:
        if not rows:
            return {}
        mx = lambda k: np.max([r[k] for r in rows], axis=0).round(4).tolist()  # noqa: E731
        return {"payload_kg": rows[0]["payload_kg"], "com_tool_m": rows[0]["com_tool_m"],
                "inertial_tau_max_tool_Nm": mx("inertial_tau_max_tool_Nm"), "inertial_tau_p99_tool_Nm": mx("inertial_tau_p99_tool_Nm"),
                "inertial_f_max_N": max(r["inertial_f_max_N"] for r in rows), "hits": sum(r["hits"] for r in rows),
                "hit_ang_impulse_max_tool_Nms": mx("hit_ang_impulse_max_tool_Nms"),
                "hit_peak_torque_max_tool_Nm": mx("hit_peak_torque_max_tool_Nm"),
                "hit_peak_torque_med_tool_Nm": np.median([r["hit_peak_torque_med_tool_Nm"] for r in rows], axis=0).round(3).tolist(),
                "hit_impulse_max_Ns": max(r["hit_impulse_max_Ns"] for r in rows), "contact_s_assumed": rows[0]["contact_s_assumed"],
                **({"slip_per_seed": [r.get("slip") for r in rows]} if any(r.get("slip") for r in rows) else {})}
