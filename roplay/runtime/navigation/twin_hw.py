"""The vendor GDK's base + arm calls answered by the twin, so RealG2's whole code path (mirror,
safety checks, gate, Servo, g2base's drive loop, real_base's frames) runs against physics: the
rehearsal for go_station --twin and the tests. Odometry has its own origin (ODOM_ORIGIN, in the
venue frame), as on the robot.
"""

from __future__ import annotations

import math
import types
from typing import Callable, Optional, Tuple

from roplay.robot.interface import PathBlocked

Pose = Tuple[float, float, float]
ODOM_ORIGIN: Pose = (0.7, -1.3, 2.0)  # anything but the identity: frame mistakes show


def compose(a: Pose, b: Pose) -> Pose:
    c, s = math.cos(a[2]), math.sin(a[2])
    yaw = a[2] + b[2]
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], math.atan2(math.sin(yaw), math.cos(yaw))


def inverse(a: Pose) -> Pose:
    c, s = math.cos(a[2]), math.sin(a[2])
    return -(c * a[0] + s * a[1]), s * a[0] - c * a[1], -a[2]


def _quat(yaw):
    return types.SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


class TF:
    """TF as the GDK gives it: the odom frame's pose in base_link."""

    def __init__(self, pose_in_odom: Callable[[], Pose]):
        self.pose_in_odom = pose_in_odom

    def get_all_tf_from_base_link(self):
        x, y, yaw = inverse(self.pose_in_odom())
        t = types.SimpleNamespace(translation=types.SimpleNamespace(x=x, y=y, z=0.0), rotation=_quat(yaw))
        return [types.SimpleNamespace(child_frame_id="odom", frame_id="base_link", transform=t)]


class Pnc:
    """relative_move runs the move at once (`move(dx, dy, dyaw)`), then reports SUCCEEDED (9); a
    move that raises PathBlocked reports the vendor's collision message (FAILED, 8). `during`:
    called first with (pnc, leg); True leaves the task RUNNING (a test changes the world mid-move)."""

    def __init__(self, move: Callable[[float, float, float], None], during=None):
        self.move, self.during = move, during
        self.id, self.state, self.msg = 0, 9, ""
        self.sent, self.cancelled = [], []

    def relative_move(self, req):
        t, q = req.target.position, req.target.orientation
        leg = (t.x, t.y, 2 * math.atan2(q.z, q.w))
        self.sent.append(leg)
        self.id += 1
        self.state, self.msg = 2, ""
        if self.during is not None and self.during(self, leg):
            return
        try:
            self.move(*leg)
            self.state = 9
        except PathBlocked:
            self.state, self.msg = 8, "collision wait time exceeded!"

    def get_task_state(self):
        return types.SimpleNamespace(id=self.id, state=self.state, message=self.msg)

    def cancel_task(self, tid):
        self.cancelled.append(tid)
        if self.state not in (0, 7, 8, 9):  # a healthy base cancels cleanly (12-08 boot 29)
            self.state = 7


def healthy_power(**kw):
    """get_chassis_power_state() of a base that can drive (12-08 read-only check: rails on, charger
    out; the pedal fault reads 1 on every boot and doesn't stop driving)."""
    f = dict(charge_plug_insert_state=0, emergency_stop_pedal_state=0, emergency_stop_pedal_fault_state=1,
             chassis_left_traction_motor_power_state=1, chassis_right_traction_motor_power_state=1,
             chassis_left_steering_motor_power_state=1, chassis_right_steering_motor_power_state=1)
    f.update(kw)
    return types.SimpleNamespace(**f)


def gdk_module():
    """What g2base needs from the GDK module: NaviReq."""
    def navi_req():
        return types.SimpleNamespace(target=types.SimpleNamespace(
            position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
            orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)))
    return types.SimpleNamespace(NaviReq=navi_req)


def joint_states(sim):
    """get_joint_states() as the GDK gives it, from a SimRobot: position, velocity and effort per joint.
    Effort is the motor's torque as the real robot reports it (gravity included: "arms at rest read the
    gravity torque", docs/g2_robot.md), so the twin's gravity compensation is added back to its actuator
    force."""
    m, d = sim.m, sim.d
    out = []
    for n in sim.profile.joints:
        j = m.joint(n)
        dof = int(j.dofadr[0])
        eff = float(d.qfrc_actuator[dof])
        if not int(m.jnt_actgravcomp[j.id]):
            eff += float(d.qfrc_gravcomp[dof])
        out.append({"name": n, "position": float(d.qpos[int(j.qposadr[0])]), "velocity": float(d.qvel[dof]),
                    "effort": eff, "error_code": 0})
    return {"states": out}


class SimGDK:
    """GDK robot calls answered by a SimRobot (joints, servo, grippers, health, chassis power)."""

    def __init__(self, sim):
        self.sim = sim

    def sleep(self, dt):  # the robot holds its targets while nothing streams (the vendor watchdog)
        if dt > 0:
            if self.sim._last_servo_t is not None:
                self.sim.end_servo()
            self.sim.advance(dt)

    def get_joint_states(self):
        return joint_states(self.sim)

    def get_joint_limits(self):
        from g2math import LIMIT_MARGIN
        return {n: {"min": self.sim.profile.safe_range(n)[0] - LIMIT_MARGIN,
                    "max": self.sim.profile.safe_range(n)[1] + LIMIT_MARGIN} for n in self.sim.profile.joints}

    def joint_servo_control(self, req):
        gap = self.sim.profile.control.watchdog_gap_s
        if self.sim._last_servo_t is not None and self.sim.now() - self.sim._last_servo_t > gap:
            self.sim.end_servo()
        self.sim.servo(list(req.joint_names), list(req.joint_positions))
        return 0

    def get_motion_control_status(self):
        return types.SimpleNamespace(error_code=0, error_msg="")

    def get_whole_body_status(self):
        return {"chassis_error": 0}

    def get_chassis_power_state(self):
        return healthy_power()

    def move_end_effector_joint(self, pos, vel, group):
        self.sim.command_end_effector(group, list(pos))

    def get_end_state(self):
        return {f"{n.split('_')[0]}_end_state": {"end_states": [
            {"position": self.sim.end_effector_state(n).position[0], "effort": 0.0, "err_code": 0}]}
            for n in self.sim.profile.end_effectors}


def twin_base(sim, g2base, gate, health, overshoot: float = 0.0, log=lambda s: None,
              odom_origin: Pose = ODOM_ORIGIN):
    """(SimGDK, g2base.Base) driving `sim`'s base like the vendor's relative moves (its obstacle
    stop included). `overshoot`: every translation goes this much too far (the real drive: 4-6 cm)."""
    gdk = SimGDK(sim)

    def move(dx, dy, dyaw):
        if sim._last_servo_t is not None:
            raise AssertionError("the base was asked to move while the arms were streaming")
        n = math.hypot(dx, dy)
        f = (n + overshoot) / n if n > 0 else 0.0
        x, y, yaw = sim.base_pose()
        gx, gy, _ = compose((x, y, yaw), (dx * f, dy * f, 0.0))
        sim._drive([(x, y), (gx, gy)], yaw + math.atan2(math.sin(dyaw), math.cos(dyaw)), face=False)

    def odom() -> Pose:
        return compose(inverse(odom_origin), sim.base_pose())

    base = g2base.Base(gdk_module(), gdk, TF(odom), Pnc(move), gate, health, log=log, sleep=gdk.sleep,
                       clock=sim.now, who="twin")
    return gdk, base


def load_g2_modules(here: Optional[str] = None):
    """(g2common, motion_gate, g2base, real_g2): the standalone modules next to RealG2 (they import
    the vendor GDK; a stand-in module is put in its place when it isn't installed)."""
    import os
    import sys

    here = here or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "g2")
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import agibot_gdk  # noqa: F401
    except ImportError:
        fake = types.ModuleType("agibot_gdk")
        fake.JointServoControlReq = lambda: types.SimpleNamespace()
        sys.modules["agibot_gdk"] = fake
    import g2base
    import g2common
    import motion_gate
    import real_g2

    return g2common, motion_gate, g2base, real_g2
