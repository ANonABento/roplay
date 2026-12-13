"""What the arm actually did in a twin rally: per joint peak speed, acceleration and torque against the vendor URDF's
limits, the arm's lag behind its command, and where a brake from every moving tick would have left the blade (cap
sweep, run 4). Twin only, read-only: it measures, it never commands or changes a limit.

    log = ArmDynLog(tw)            # tw: roplay.rally.twin.RallyTwin
    ... in the rally's on_tick: log.tick(now)
    log.summary()                  # JSON-able; merge seeds with ArmDynLog.merge([...])

Torque: the twin's position actuator (kp, kv: the joint controller) is clipped at the URDF effort; gravity is
carried by MuJoCo's gravcomp *outside* the actuator, so the motor's torque on a real arm is the actuator's plus
the gravity term. Both are reported (`tau_ctrl`, `tau_motor`).

Braking (assumed, not measured: the robot's deceleration is the R1 arm step's measurement): each joint brakes
independently at `a` rad/s^2 from its measured speed, q_stop = q + qd |qd| / 2a; the blade's travel to there,
the paddle's farthest corner from the shoulder at q_stop (vs the person rule's `person_reach_m`) and whether the
rally gate (no margin) still clears q_stop.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

# The vendor URDF (data/twin/g2/mj*/g2_crs_omnipicker.urdf, arm_r joints 1-7; read 2026-12-07): velocity rad/s,
# effort N*m. The profile's servo cap (0.3 rad/s) is ours, far under these.
URDF_VEL = (3.9, 3.9, 3.6, 3.6, 4.7, 4.7, 4.7)
URDF_EFFORT = (108.0, 108.0, 35.0, 35.0, 18.0, 18.0, 18.0)
DECELS = (5.0, 25.0)

# P1 (docs/ping_pong_mvp_plan.md, 12-11): the arm's response AT SPEED, opt-in for the rally twin (rally_eval
# --arm-response). scripts/analysis/rally_arm_match.py --fit replays the 12-08 stop-test traces (right joints 1 + 4
# together, peaks 5/6 of caps 1.0 / 1.5 / 2.0) in the twin: as built the twin trails its command by 50-68 ms at every
# speed, the real arm by 76-82 ms at 1.0 rising to 92-100 ms at 2.0 (RMS twin - real 8-12 / 21-25 / 34-46 mrad at
# 1.0 / 1.5 / 2.0). ARM_RESPONSE_MEASURED (fitted <= 0.35 rad/s) still trails too little (64-74 ms). The fit at
# speed (traces at cap >= 1.5): j1 40 ms + kv 16, j4 70 ms + kv 4 -> lag within 2-10 ms of the real arm at every cap,
# RMS 4-7 / 10-12 / 13-28 mrad (results/ping_pong_p1/arm_match_fit.json). Left: the real arm's overshoot at 2.0
# (peaks 2.1-2.7 rad/s on a 2.0 command). Only j1 and j4 were recorded at speed: j2 / j3 take j1's (shoulder,
# similar slow-speed fits), j5-j7 keep the slow fit (ARM_RESPONSE_MEASURED) until R3's shadow swings record them.
ARM_RESPONSE_FAST_1208 = {
    "idx61_arm_r_joint1": (0.040, 16.0), "idx62_arm_r_joint2": (0.040, 16.0), "idx63_arm_r_joint3": (0.040, 16.0),
    "idx64_arm_r_joint4": (0.070, 4.0), "idx65_arm_r_joint5": (0.050, 3.0), "idx66_arm_r_joint6": (0.055, 3.0),
    "idx67_arm_r_joint7": (0.045, 3.0),
}


def apply_arm_response(robot, kind: str):
    """Twin only: make SimRobot `robot`'s right arm answer as `kind` -- "built" (no change), "measured" (the slow fit,
    g2_model.ARM_RESPONSE_MEASURED) or "fast" (ARM_RESPONSE_FAST_1208). Returns {joint: (dead s, kv)} applied."""
    if kind in (None, "", "built"):
        return {}
    if kind == "measured":
        return robot.use_measured_arm_response()
    if kind == "fast":
        return robot._use_response(ARM_RESPONSE_FAST_1208)
    raise ValueError(f"unknown arm response {kind!r}")
MOVING = 0.05  # rad/s: a tick counts for the braking table when some joint moves faster than this


class ArmDynLog:
    def __init__(self, tw, decels: Sequence[float] = DECELS, gate_check: bool = True):
        from roplay.rally.geometry import paddle_corners

        self.tw, self.r = tw, tw.rally
        self.names: List[str] = list(self.r.names)
        m = tw.robot.m
        self.dof = np.array([m.jnt_dofadr[m.joint(n).id] for n in self.names])
        self.act = np.array([m.actuator(n).id for n in self.names])
        self.effort = np.array([abs(m.jnt_actfrcrange[m.joint(n).id][1]) or e for n, e in zip(self.names, URDF_EFFORT)])
        self.vlim = np.array(URDF_VEL[: len(self.names)])
        self.shoulder = np.asarray(self.r.gate.shoulder_table, float)
        self.reach_rule = float(self.r.cfg.person_reach_m)
        self._corners = paddle_corners
        self.decels, self.gate_check = tuple(decels), gate_check
        n = len(self.names)
        self.vmax, self.amax = np.zeros(n), np.zeros(n)
        self.tau_ctrl, self.tau_motor = np.zeros(n), np.zeros(n)
        self.sat = np.zeros(n, int)
        self.qmin, self.qmax = np.full(n, np.inf), np.full(n, -np.inf)  # run 8: the range each joint used
        self.lag: List[float] = []  # worst joint |command - measured|, rad, moving ticks
        self.reach_max = 0.0
        self.stop = {a: {"blade": [], "reach": 0.0, "gate_fail": 0, "t_max": 0.0} for a in self.decels}
        self.ticks = self.moving = 0
        self._prev = None  # (now, qd)

    def _blade_corners(self, q: Dict[str, float]):
        pos, R = self.r.kin.fk(q)
        b = self.r.table.to_table(pos)
        return b, self._corners(b, self.r.table.rot_to_table(R), self.r.cfg)

    def tick(self, now: float) -> None:
        d = self.tw.robot.d
        q = np.array(self.tw.robot.joint_positions(self.names))
        qd = d.qvel[self.dof].copy()
        self.ticks += 1
        self.vmax = np.maximum(self.vmax, np.abs(qd))
        self.qmin, self.qmax = np.minimum(self.qmin, q), np.maximum(self.qmax, q)
        if self._prev is not None and now - self._prev[0] > 1e-6:
            self.amax = np.maximum(self.amax, np.abs(qd - self._prev[1]) / (now - self._prev[0]))
        self._prev = (now, qd)
        tc = d.actuator_force[self.act]
        tm = tc + d.qfrc_gravcomp[self.dof]
        self.tau_ctrl = np.maximum(self.tau_ctrl, np.abs(tc))
        self.tau_motor = np.maximum(self.tau_motor, np.abs(tm))
        self.sat += np.abs(tc) >= 0.98 * self.effort
        c = self.tw.blade, self.tw.blade_R
        corners = self._corners(c[0], c[1], self.r.cfg)
        self.reach_max = max(self.reach_max, float(np.linalg.norm(corners - self.shoulder, axis=1).max()))
        if np.abs(qd).max() < MOVING:
            return
        self.moving += 1
        cmd = np.array(self.tw.robot.commanded_positions(self.names))
        self.lag.append(float(np.abs(cmd - q).max()))
        b0 = self.tw.blade
        for a in self.decels:
            qs = q + qd * np.abs(qd) / (2 * a)
            qsd = dict(zip(self.names, qs.tolist()))
            b, cs = self._blade_corners(qsd)
            st = self.stop[a]
            st["blade"].append(float(np.linalg.norm(b - b0)))
            st["reach"] = max(st["reach"], float(np.linalg.norm(cs - self.shoulder, axis=1).max()))
            st["t_max"] = max(st["t_max"], float(np.abs(qd).max() / a))
            if self.gate_check and not self.r.gate.pose(qsd).ok:
                st["gate_fail"] += 1

    def summary(self) -> dict:
        lag = np.array(self.lag) if self.lag else np.zeros(1)
        return {"names": self.names, "ticks": self.ticks, "moving_ticks": self.moving,
                "vmax": self.vmax.round(3).tolist(), "amax": self.amax.round(1).tolist(),
                "tau_ctrl": self.tau_ctrl.round(2).tolist(), "tau_motor": self.tau_motor.round(2).tolist(),
                "sat_ticks": self.sat.tolist(), "qmin": self.qmin.round(4).tolist(), "qmax": self.qmax.round(4).tolist(),
                "lag_max_mrad": round(float(lag.max()) * 1e3, 1),
                "lag_p99_mrad": round(float(np.percentile(lag, 99)) * 1e3, 1), "reach_max_m": round(self.reach_max, 3),
                "stop": {str(a): {"blade_max_m": round(max(s["blade"], default=0.0), 3),
                                  "blade_p99_m": round(float(np.percentile(s["blade"], 99)) if s["blade"] else 0.0, 3),
                                  "reach_max_m": round(s["reach"], 3), "gate_fail_ticks": s["gate_fail"],
                                  "stop_time_max_s": round(s["t_max"], 3)} for a, s in self.stop.items()}}

    @staticmethod
    def merge(rows: List[dict], person_reach_m: float = 1.10) -> dict:
        """Seeds -> one row: maxima of maxima, sums of counts, plus the fractions of the URDF limits."""
        if not rows:
            return {}
        mx = lambda k: np.max([r[k] for r in rows], axis=0)  # noqa: E731
        vmax, amax, tc, tm = mx("vmax"), mx("amax"), mx("tau_ctrl"), mx("tau_motor")
        vl, ef = np.array(URDF_VEL[: len(vmax)]), np.array(URDF_EFFORT[: len(vmax)])
        reach = max(r["reach_max_m"] for r in rows)
        out = {"names": rows[0]["names"], "vmax": vmax.round(3).tolist(), "vmax_frac_urdf": (vmax / vl).round(3).tolist(),
               "amax": amax.round(1).tolist(), "tau_ctrl": tc.round(2).tolist(), "tau_motor": tm.round(2).tolist(),
               "tau_motor_frac_urdf": (tm / ef).round(3).tolist(), "sat_ticks": np.sum([r["sat_ticks"] for r in rows], axis=0).tolist(),
               "lag_max_mrad": max(r["lag_max_mrad"] for r in rows), "lag_p99_mrad": max(r["lag_p99_mrad"] for r in rows),
               "reach_max_m": reach, "person_reach_m": person_reach_m, "reach_margin_m": round(person_reach_m - reach, 3),
               "moving_ticks": int(sum(r["moving_ticks"] for r in rows)), "stop": {}}
        if all("qmin" in r for r in rows):  # run 8
            out["qmin"] = np.min([r["qmin"] for r in rows], axis=0).round(4).tolist()
            out["qmax"] = np.max([r["qmax"] for r in rows], axis=0).round(4).tolist()
        for a in rows[0]["stop"]:
            s = [r["stop"][a] for r in rows]
            rs = max(x["reach_max_m"] for x in s)
            out["stop"][a] = {"blade_max_m": max(x["blade_max_m"] for x in s), "blade_p99_m": max(x["blade_p99_m"] for x in s),
                              "stop_time_max_s": max(x["stop_time_max_s"] for x in s), "reach_max_m": rs,
                              "reach_margin_m": round(person_reach_m - rs, 3),
                              "gate_fail_ticks": int(sum(x["gate_fail_ticks"] for x in s))}
        return out
