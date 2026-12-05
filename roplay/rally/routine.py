"""Rung 0, "hold the line": the robot calls a zone, glides the paddle there before the person's hit,
holds it still through the point, and reports what happened (docs/research/ping_pong.md).

Every arm command goes through `Robot.servo()` -- on the robot that is RealG2's per-tick position
check, reflex, motion gate (PAUSE holds, STOP raises) and speed cap, with its safety receipt; in
the twin SimRobot's. On top of that, the rally's own gate (roplay.rally.safety_gate) clears every
pose along the glide, and no motion starts or continues while a person is within reach.

Lifecycle (RallyPhase): SETTING -> READY -> POINT -> POST, or ABORTING from any of them. Only the
right arm's joints are ever commanded: head, torso / waist and the left arm are not touched (the
head cameras ride on the torso). During READY / POINT the robot's reflex is the rally's stop-word
reflex: table clacks and chatter don't hold the arm, "stop" / "freeze" do.

    rally = Rally(robot, kin, gate, cfg, tracker, on_tick=twin.tick)
    rally.zones                       # {"forehand": blade centre (table frame), ...}
    r = rally.play_point("forehand")  # RallyReceipt
"""

from __future__ import annotations

import logging
import math
import re
from typing import Callable, Dict, List, Optional

import numpy as np

from roplay.rally import ballistics as bl
from roplay.rally.config import RallyConfig, arm_speed
from roplay.rally.ekf import BallEKF
from roplay.rally.geometry import TableFrame
from roplay.rally.paddle import PaddleKin
from roplay.rally.safety_gate import GateResult, SafetyGate
from roplay.rally.schemas import RallyPhase, RallyReceipt
from roplay.robot.interface import Interrupted
from roplay.robot.safety import SafetyViolation
from roplay.voice.loop import is_stop

log = logging.getLogger(__name__)

READY_X = -bl.TABLE_X - 0.05  # blade centre 5 cm behind the robot's end line
READY_Z = 0.30  # above the table top
FACE = np.array([1.0, 0.0, 0.0])  # the hitting face looks at the person
RALLY_STOP = {"stop", "freeze", "abort", "halt"}
SERVE_VX = -0.5  # m/s: the ball is coming once it moves toward the robot this fast...
SERVE_X = 1.0  # ...on the robot's side of this line
LOST_S = 1.0  # no sighting for this long in a point: the ball is gone
PASS_BEHIND = 0.15  # m behind the blade: it got past
STAGE_X, STAGE_Z = -bl.TABLE_X - 0.10, 0.40  # the blade's way in: just behind the end line (corners stay behind it), well up
WAYPOINT_M = 0.04
SHORT_M = 0.5  # a ball that never came this close to the blade died short
FREEZE_S = 2.0 / 30.0  # s before the predicted contact: stop updating the prediction


def heard_stop(text: str) -> bool:
    """Words that end a point: the voice loop's stop phrases, or any of RALLY_STOP in the line."""
    return is_stop(text) or any(w in RALLY_STOP for w in re.findall(r"[a-z]+", text.lower()))


class StopWordReflex:
    """The robot's reflex during a point: trips only on stop words (`heard(text)` from the voice
    loop's transcripts). Robot.servo / SimRobot call it every tick; a reason holds the arm."""

    def __init__(self):
        self._why: Optional[str] = None
        self.ignored: List[str] = []

    def heard(self, text: str) -> bool:
        if heard_stop(text):
            self._why = f'heard "{text}"'
            return True
        self.ignored.append(text)
        return False

    def __call__(self, now: float) -> Optional[str]:
        why, self._why = self._why, None
        return why


def zones_for(kin: PaddleKin, gate: SafetyGate, table: TableFrame, seed: Dict[str, float]):
    """Zones the arm can hold: blade centres along the robot's end line at READY_Z, from what the
    arm actually reaches (no hand-set coordinates): the reachable span split into right / middle /
    left, named for the person facing the robot's right-handed paddle. Returns
    ({zone: blade centre (table frame)}, {zone: arm joints})."""
    found: Dict[float, Dict[str, float]] = {}
    q = dict(seed)
    for y in np.arange(0.0, -0.76, -0.05).tolist() + np.arange(0.05, 0.76, 0.05).tolist():
        if y == 0.05:
            q = found.get(0.0, dict(seed))  # the left half: start again from the middle
        p = np.array([READY_X, y, READY_Z])
        good, qq, *_ = kin.solve(table.to_base(p), table.dir_to_base(FACE), q)
        if good and gate.pose(qq).ok:
            found[round(y, 2)] = qq
            q = qq
    if not found:
        return {}, {}
    ys = sorted(found)
    lo, hi = ys[0] + 0.05 if len(ys) > 2 else ys[0], ys[-1] - 0.05 if len(ys) > 2 else ys[-1]
    names = {"forehand": lo, "middle": 0.5 * (lo + hi), "backhand": hi} if hi - lo >= 0.2 else {"middle": 0.5 * (lo + hi)}
    zones, qs = {}, {}
    for name, y in names.items():
        y = min(found, key=lambda k: abs(k - y))  # a solved point
        zones[name], qs[name] = np.array([READY_X, y, READY_Z]), found[y]
    return zones, qs


class Rally:
    def __init__(self, robot, kin: PaddleKin, gate: SafetyGate, cfg: RallyConfig, tracker,
                 table: TableFrame, persons=None, on_tick: Optional[Callable[[float], None]] = None,
                 vel_override: Optional[float] = None, zones: Optional[Dict[str, np.ndarray]] = None):
        self.robot, self.kin, self.gate, self.cfg = robot, kin, gate, cfg
        self.tracker, self.table, self.persons = tracker, table, persons
        self.on_tick = on_tick or (lambda now: None)
        self.vel = arm_speed(robot.profile if hasattr(robot, "profile") else kin.profile, vel_override)
        self.names = list(kin.joints)
        self.rate = kin.profile.control.joint_servo_rate_hz
        self.phase = RallyPhase.INTERMISSION
        self.phases: List[tuple] = []  # (time, phase) for the log / tests
        self.reflex = StopWordReflex()
        self.score = {"robot": 0, "human": 0}
        self.min_clear = (math.inf, math.inf)
        self._q_zone: Dict[str, Dict[str, float]] = {}
        if zones is None:
            zones, self._q_zone = zones_for(kin, gate, table, self._q_now())
        self.zones = zones
        self.called: Optional[str] = None
        self.target: Optional[np.ndarray] = None  # where the person is asked to aim (table frame); None: the
        # called zone's point (rung 0). The block game (roplay.rally.block) asks for its contact point
        self.points = 0  # points started (the twin's person serves once per point)

    # --- helpers -------------------------------------------------------------------
    def _q_now(self) -> Dict[str, float]:
        return dict(zip(self.names, self.robot.joint_positions(self.names)))

    def _set(self, phase: RallyPhase) -> None:
        self.phase = phase
        self.phases.append((self.robot.now(), phase))

    def _person(self) -> GateResult:
        if self.persons is None:
            return GateResult(True)
        return self.gate.person(self.persons.points(self.robot.now()))

    def _tick(self, q: Dict[str, float]) -> None:
        self.robot.servo(self.names, [q[n] for n in self.names])
        self.on_tick(self.robot.now())

    def _hold_ticks(self, q: Dict[str, float], secs: float) -> None:
        for _ in range(max(1, round(secs * self.rate))):
            self._tick(q)

    def zone_q(self, zone: str) -> Optional[Dict[str, float]]:
        if zone not in self._q_zone:
            ok, q, pe, ae, problems = self.kin.solve(self.table.to_base(self.zones[zone]),
                                                     self.table.dir_to_base(FACE), self._q_now())
            if not ok:
                log.info("[rally] zone %s unreachable: %s", zone, problems)
                return None
            self._q_zone[zone] = q
        return self._q_zone[zone]

    def _receipt(self, outcome, reason="none", zone="", peak=0.0, offset=None, notes="", hits: int = 0) -> RallyReceipt:
        if outcome in ("blocked", "human_missed"):
            self.score["robot"] += 1
        elif outcome in ("passed", "return_out", "robot_missed"):
            self.score["human"] += 1
        return RallyReceipt(outcome=outcome, abort_reason=reason, zone=zone, peak_ball_speed_ms=round(peak, 2),
                            min_table_clearance_m=round(self.min_clear[0], 3),
                            min_net_clearance_m=round(self.min_clear[1], 3),
                            contact_offset_m=None if offset is None else round(offset, 3), rally_hits=hits,
                            score_robot=self.score["robot"], score_human=self.score["human"], notes=notes)

    # --- the glide --------------------------------------------------------------------
    def _q_cmd(self) -> Dict[str, float]:
        """Where the arm was last told to be: a moving arm trails its command by a few mrad, and a
        stream started from the measured joints jumps (RealG2 carries on from the command too)."""
        return dict(zip(self.names, self.robot.commanded_positions(self.names)))

    def glide(self, path: List[Dict[str, float]]) -> None:
        """One min-jerk sweep through joint waypoints (piecewise straight in joint space), peak
        joint speed <= the cap; the person check every tick. Raises Interrupted (reflex / person):
        the arm then holds where it is."""
        nodes = [self._q_cmd()] + list(path)
        seg = [max(abs(b[n] - a[n]) for n in self.names) for a, b in zip(nodes, nodes[1:])]
        total = sum(seg)
        if total < 1e-6:
            return
        dur = max(0.3, 1.875 * total / (self.vel * 0.95))  # min-jerk peaks at 1.875x the mean speed
        steps = max(1, math.ceil(dur * self.rate))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        for k in range(1, steps + 1):
            p = self._person()
            if not p.ok:
                self.robot.end_servo()
                raise Interrupted(p.detail, self.robot.now())
            u = k / steps
            d = total * u * u * u * (10 - 15 * u + 6 * u * u)
            i = min(int(np.searchsorted(cum, d, side="right")) - 1, len(seg) - 1)
            a = 0.0 if seg[i] < 1e-9 else (d - cum[i]) / seg[i]
            q0, q1 = nodes[i], nodes[i + 1]
            self._tick({j: q0[j] + a * (q1[j] - q0[j]) for j in self.names})

    def route(self, q_t: Dict[str, float], zone: str):
        """Joint waypoints to glide through to q_t, every pose on the way cleared by the gate:
        straight there if that's clear; else a Cartesian path for the blade -- up behind the end
        line, across, then forward into the zone -- IK'd every few cm (from the tucked arm a straight
        joint line swings the paddle under the table's height). Returns (waypoints, None) or
        (None, the gate's refusal)."""
        q0 = self._q_cmd()
        direct = self.gate.path(q0, q_t)
        if direct.ok:
            self.min_clear = (direct.table_clearance, direct.net_clearance)
            return [q_t], None
        pos, R = self.kin.fk(q0)
        p0, n0 = self.table.to_table(pos), self.table.R @ R[:, 2]
        z = self.zones[zone]
        a = np.array([max(p0[0], STAGE_X), p0[1], max(p0[2], STAGE_Z)])  # out to the staging line (or straight up)
        b = np.array([STAGE_X, z[1], STAGE_Z])
        pts, normals = [], []
        corners = [p0, a, b, z]
        total = sum(np.linalg.norm(y - x) for x, y in zip(corners, corners[1:]))
        done = 0.0
        for x, y in zip(corners, corners[1:]):
            L = float(np.linalg.norm(y - x))
            for k in range(1, max(1, math.ceil(L / WAYPOINT_M)) + 1):
                f = k / max(1, math.ceil(L / WAYPOINT_M))
                pts.append(x + f * (y - x))
                w = min(1.0, (done + f * L) / max(total * 0.5, 1e-6))  # face turns to the person over the first half
                nn = (1 - w) * n0 + w * FACE
                normals.append(nn / np.linalg.norm(nn))
            done += L
        qs, prev, worst = [], q0, (math.inf, math.inf)
        for p, nn in zip(pts, normals):
            ok, q, _, _, problems = self.kin.solve(self.table.to_base(p), self.table.dir_to_base(nn), prev,
                                                   align_cost=0.05, angle_tol=60.0)
            if not ok:
                return None, GateResult(False, "out_of_reach", f"no arm pose on the way to the {zone} zone "
                                        f"(blade at {np.round(p, 2).tolist()}: {'; '.join(problems)})")
            g = self.gate.path(prev, q, n=4)
            if not g.ok:
                return None, g
            worst = (min(worst[0], g.table_clearance), min(worst[1], g.net_clearance))
            qs.append(q)
            prev = q
        g = self.gate.path(prev, q_t, n=4)
        if not g.ok:
            return None, g
        qs.append(q_t)
        self.min_clear = (min(worst[0], g.table_clearance), min(worst[1], g.net_clearance))
        return qs, None

    # --- a point ---------------------------------------------------------------------------
    def play_point(self, zone: str) -> RallyReceipt:
        self.called = zone
        self.points += 1
        if zone not in self.zones:
            return self._receipt("aborted", "out_of_reach", zone, notes=f"no zone {zone!r}; zones: {', '.join(self.zones)}")
        p = self._person()
        if not p.ok:
            return self._receipt("aborted", "person_in_reach", zone, notes=p.detail)
        q_t = self.zone_q(zone)
        if q_t is None:
            return self._receipt("aborted", "out_of_reach", zone, notes="the arm can't hold that zone")
        legs, why = self.route(q_t, zone)
        if legs is None:
            return self._receipt("aborted", why.reason, zone, notes=why.detail)

        prev_reflex = getattr(self.robot, "reflex", None)
        self.robot.reflex = self.reflex
        try:
            self._set(RallyPhase.SETTING)
            self.glide(legs)
            self._set(RallyPhase.READY)
            r = self._wait_and_watch(q_t, zone)
            self._set(RallyPhase.POST)
            self._hold_ticks(q_t, self.cfg.post_contact_hold_s)
            return r
        except Interrupted as e:
            self._set(RallyPhase.ABORTING)
            reason = "person_in_reach" if "person" in e.reason else "voice_stop_word"
            return self._receipt("aborted", reason, zone, notes=f"held where it was: {e.reason}")
        except SafetyViolation as e:  # the robot's own check refused a command: nothing more moves
            self._set(RallyPhase.ABORTING)
            return self._receipt("aborted", "robot_refused", zone, notes=str(e))
        finally:
            self.robot.end_servo()
            self.robot.reflex = prev_reflex
            self._set(RallyPhase.INTERMISSION)

    def _wait_and_watch(self, q_t: Dict[str, float], zone: str) -> RallyReceipt:
        ekf = BallEKF()
        t0 = self.robot.now()
        last_seen = None
        peak = 0.0
        robot_bounce = False
        pre_contact = None  # where the last estimate before contact said the ball would cross the blade
        blade_x = float(self.zones[zone][0])
        in_point = False
        frozen = False
        prev_vz = None
        closest = np.inf  # nearest the ball got to our end (x)
        while True:
            self._tick(q_t)
            now = self.robot.now()
            fresh = False
            for obs in self.tracker.poll(now):
                if obs.stamp_s < t0:  # captured before this point was ready (the last ball, flying off)
                    continue
                if ekf.live and ekf.x[3] > 0.3 and ekf.x[0] < blade_x + 0.4 and not in_point:
                    ekf.reset()
                ekf.update(obs)
                last_seen, fresh = now, True
            if not ekf.live:
                if now - t0 > self.cfg.serve_timeout_s:
                    return self._receipt("timeout", "none", zone, notes="no hit came")
                continue
            x, v = ekf.x[:3], ekf.x[3:]
            if not in_point:
                if v[0] < SERVE_VX and x[0] < SERVE_X and ekf.n_updates >= 3:
                    in_point = True
                    self._set(RallyPhase.POINT)
                elif now - t0 > self.cfg.serve_timeout_s:
                    return self._receipt("timeout", "none", zone, notes="no hit came")
                continue
            closest = min(closest, float(x[0]))
            speed = float(np.linalg.norm(v))
            peak = max(peak, speed)
            if ekf.bounces and ekf.last_bounce_x is not None and ekf.last_bounce_x < 0:
                robot_bounce = True
            # at 30 Hz the filter may snap vz up without its model ever predicting the bounce: a
            # falling-then-rising ball low over our half bounced there too
            if fresh and prev_vz is not None and prev_vz < -0.3 and v[2] > 0.3 and x[0] < 0 and x[2] < 0.25:
                robot_bounce = True
            if fresh:
                prev_vz = float(v[2])
            # the contact prediction: updated after the bounce until the ball is two frames from the
            # blade, then frozen (after contact the filter needs a few frames to see the ball turn)
            if fresh and robot_bounce and not frozen and v[0] < 0:
                c = self._crossing(x, v, blade_x)
                if c is not None:
                    pre_contact = c[0]
                    frozen = c[1] <= FREEZE_S
            # outcomes
            if v[0] > 0.3 and x[0] < blade_x + 0.5 and robot_bounce:
                offset = None if pre_contact is None else float(np.linalg.norm(pre_contact[1:] - self.zones[zone][1:]))
                notes = "fast ball" if peak > self.cfg.max_safe_ball_speed_ms else ""
                return self._receipt("blocked", "none", zone, peak, offset, notes)
            if v[0] > 0.3 and not robot_bounce:
                return self._receipt("human_missed", "none", zone, peak, notes="net")
            if x[0] < blade_x - PASS_BEHIND:
                return self._receipt("passed" if robot_bounce else "human_missed", "none", zone, peak,
                                     notes="" if robot_bounce else "long")
            if last_seen is not None and now - last_seen > LOST_S:
                if robot_bounce and closest > blade_x + SHORT_M:  # bounced on our half, died well short
                    return self._receipt("human_missed", "none", zone, peak, notes="short")
                return self._receipt("passed" if robot_bounce else "human_missed", "none", zone, peak,
                                     notes="lost the ball")

    @staticmethod
    def _crossing(x, v, plane_x: float) -> Optional[np.ndarray]:
        """(where, in how many s) the ball, flying on from (x, v), crosses the blade's plane; None if
        it doesn't."""
        ts, ps, vs, b = bl.fly(x, v, 0.6, dt=0.004, max_bounces=2)
        for i in range(1, len(ps)):
            if ps[i - 1][0] > plane_x >= ps[i][0]:
                a = (ps[i - 1][0] - plane_x) / (ps[i - 1][0] - ps[i][0])
                return ps[i - 1] + a * (ps[i] - ps[i - 1]), float(ts[i - 1] + a * (ts[i] - ts[i - 1]))
        return None
