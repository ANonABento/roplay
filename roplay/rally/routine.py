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

import itertools
import logging
import math
import re
from typing import Callable, Dict, List, Optional

import numpy as np

from roplay.rally import ballistics as bl
from roplay.rally.config import RallyConfig, arm_speed
from roplay.rally.ekf import BallEKF
from roplay.rally.geometry import TableFrame, paddle_corners, table_distance
from roplay.rally.paddle import PaddleKin
from roplay.rally.safety_gate import GateResult, SafetyGate
from roplay.rally.schemas import RallyPhase, RallyReceipt
from roplay.robot.interface import Interrupted
from roplay.robot.safety import SafetyViolation, position_violations
from roplay.robot.speed_cap import Retimer, current_cap, current_link_limit, robot_link_step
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
# A glide route (route / route_home) keeps every paddle corner this far from the table's body (its top
# slab; geometry.table_distance), on top of the gate's over-table / net rules. Robot-day runbook: 14 cm;
# +2 cm for the table fit (stage 0b passes it at <= 2 cm drift), +1 cm for the arm trailing its command
# (glided vs planned: within 1-2 mm in the twin at 0.3 rad/s).
# 12-06: before this the tuck -> ready straight joint line swept the blade forward under the table top's
# height and passed 4.6 cm from its end (the gate passed it: never over the table). A route whose own
# endpoint is closer than this (a low set pose the gate cleared) may come as close as that endpoint, no closer.
ROUTE_CLEAR_M = 0.17
CLEAR_STEP_RAD = 0.01  # rad (worst joint) between clearance samples on a route leg (~8 mm at the blade)
LIFT_X_STEPS = (-0.08, 0.0, 0.10, 0.20)  # m: the Cartesian route's first leg rises while it comes this much forward
#  (-0.08: back, toward the body: what the closer twin_stand needs out of the tuck; each tried in turn)
BODY_GAP_M = 0.01  # the arm's gap to the robot's own body on every route leg (the IK's rule for its solutions)
GAP_STEP_RAD = 0.05  # rad (worst joint) between body-gap samples on a leg
VIA_FRACS = (0.0, 0.5, 1.0)  # a joint-space via pose: each joint this share of its way (3^7 shapes, cheapest first)
VIA_TRIES = 300  # ... checked against the gate and the clearance before falling back to the Cartesian route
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


def no_zone(rally, zone: str) -> GateResult:
    """pp-robotpath3 (12-22): the refusal for a zone the rally has no blade point for (zones_for found none, e.g. a
    twin seed whose arm stopped on the booth's counter in setup): out_of_reach, nothing moves."""
    have = ", ".join(rally.zones) or "none"
    return GateResult(False, "out_of_reach", f"no {zone} zone: the arm holds no blade point along the end line from "
                                             f"here (zones: {have})")


def arm_body_gap(kin, q: Dict[str, float]) -> float:
    """Rally.body_gap for a PaddleKin (also the planner pool's processes, roplay.rally.plan_pool)."""
    ik = kin.ik
    d = None
    if getattr(kin, "fast_ok", False):  # 12-14: the same geoms posed on fk's private MjData (mj_kinematics alone:
        d = kin.posed(q)  # the IK model's update also builds com / constraints the gaps don't read; identical gaps)
    else:
        ik.cfg.update(kin.q0_full)
        ik.set_joints(q)
    if getattr(kin, "paddle_geoms", None):  # run 6: the rigid paddle also keeps off its own arm's links
        return float(min(ik.min_gap((), data=d), kin.paddle_arm_gap(data=d)))
    return float(ik.min_gap((), data=d))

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
        if zone not in self._q_zone and zone not in self.zones:  # pp-robotpath3: no such zone here (none found)
            return None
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
        """A sweep through joint waypoints (piecewise straight in joint space), peak joint speed <= the
        cap, acceleration bounded through the corners (glide_profile); the person check every tick. Raises Interrupted (reflex / person):
        the arm then holds where it is. With a two-cap governor on the robot (roplay.robot.speed_cap)
        the sweep is planned at self.vel and played on the cap of each tick: same path, slower when
        the cap drops. At NEAR's link-point speed (speed_caps.near_link_speed_m_s) the same way: played
        no faster than every link point allows, on its path."""
        from roplay.rally import glide_profile

        nodes = [self._q_cmd()] + list(path)
        seg = [max(abs(b[n] - a[n]) for n in self.names) for a, b in zip(nodes, nodes[1:])]
        if sum(seg) < 1e-6:
            return
        # 12-22 (pp-robotpath2): on the same legs, acceleration-bounded through each corner (glide_profile; the
        # min-jerk sweep with ROPLAY_GLIDE_PROFILE=minjerk)
        samples = glide_profile.samples(nodes, self.names, self.vel, self.rate)
        gov = getattr(self.robot, "speed_cap", None)
        rt = None
        if gov is not None or current_link_limit(self.robot):
            rt = Retimer([[nodes[0][j] for j in self.names]] + [[s[j] for j in self.names] for s in samples],
                         self.rate, gov.decel if gov is not None else self.robot.profile.speed_caps.envelope_decel_rad_s2,
                         link_step=robot_link_step(self.robot, self.names))
            samples = iter(lambda: None if rt.done else dict(zip(
                self.names, rt.next(current_cap(self.robot), current_link_limit(self.robot)))), None)
        for q in samples:
            p = self._person()
            if not p.ok:
                self.robot.end_servo()
                raise Interrupted(p.detail, self.robot.now())
            self._tick(q)

    # --- routes (12-06: every leg kept ROUTE_CLEAR_M from the table's body and clear of the robot's body) ---
    def table_distance(self, q: Dict[str, float]) -> float:
        """Closest paddle corner to the table's body (m) at arm joints q."""
        pos, R = self.kin.fk(q)
        return table_distance(paddle_corners(pos, R, self.cfg) @ self.table.R.T + self.table.t)

    def leg_distance(self, q0: Dict[str, float], q1: Dict[str, float]) -> float:
        """The least table_distance on the straight joint line q0 -> q1 (how the arm glides)."""
        span = max((abs(q1[j] - q0[j]) for j in q1), default=0.0)
        n = max(2, int(math.ceil(span / CLEAR_STEP_RAD)))
        return min(self.table_distance({j: q0[j] + k / n * (q1[j] - q0[j]) for j in q1}) for k in range(n + 1))

    def body_gap(self, q: Dict[str, float]) -> float:
        """The arm's gap to the robot's own body / other arm at joints q (the IK's min_gap, the same
        check every IK solution passes)."""
        return arm_body_gap(self.kin, q)

    def leg(self, q0: Dict[str, float], q1: Dict[str, float], need: float) -> GateResult:
        """One straight joint-space leg of a glide route: the rally gate (table / net), every pose
        `need` from the table's body, and the arm BODY_GAP_M from the robot's body. Returns the gate's
        result (ok, with its clearances) or the first refusal."""
        g = self.gate.path(q0, q1)
        if not g.ok:
            return g
        if self.leg_distance(q0, q1) < need:
            return GateResult(False, "too_close_to_table", f"passes the table's body closer than {need * 100:.0f} cm")
        span = max((abs(q1[j] - q0[j]) for j in q1), default=0.0)
        n = max(1, int(math.ceil(span / GAP_STEP_RAD)))
        gap_need = getattr(self, "_gap_need", BODY_GAP_M)
        for k in range(n + 1):
            gap = self.body_gap({j: q0[j] + k / n * (q1[j] - q0[j]) for j in q1})
            if gap < gap_need:
                return GateResult(False, "robot_refused", f"the arm passes {gap * 1e3:.0f} mm from the robot's body")
        return g

    def _bad_pose(self, q: Dict[str, float]) -> bool:
        """A via pose the robot's own position rules would refuse (safe ranges, coupled limits like
        |j6| + |j7|), with a hair of margin. Both rule sets are convex, so a straight joint line between
        two poses that pass passes too."""
        if position_violations(self.kin.profile, q):
            return True
        for rule in self.kin.profile.safety_rules.sum_abs_max:
            if all(j in q for j in rule.joints) and sum(abs(q[j]) for j in rule.joints) > rule.max - 0.01:
                return True
        return False

    def _legs_ok(self, nodes: List[Dict[str, float]], need: float) -> Optional[List[GateResult]]:
        out = []
        for x, y in zip(nodes, nodes[1:]):
            g = self.leg(x, y, need)
            if not g.ok:
                return None
            out.append(g)
        return out

    def _take(self, nodes, gs):
        self.min_clear = (min(g.table_clearance for g in gs), min(g.net_clearance for g in gs))
        return [dict(n) for n in nodes[1:]]

    def route(self, q_t: Dict[str, float], zone: str):
        """Joint waypoints to glide through to q_t. Every leg passes `leg` (the rally gate, ROUTE_CLEAR_M
        from the table's body, clear of the robot's body). Tried in order, the first that passes wins:
        straight there; one joint-space via pose (some joints lead: from the tuck the forearm lifts the
        paddle before the shoulder swings it forward); a Cartesian path for the blade -- up first
        (rising in place, a little back or forward), out to behind the end line, across, then into the
        zone -- IK'd every few cm, then shortcut; the joints moved in three groups one after the other.
        Returns (waypoints, None) or (None, the last refusal); a zone this stand has none of (pp-robotpath3: the
        arm holds no blade point along the end line from here, `zones == {}`) is a refusal, not a KeyError."""
        if zone not in self.zones:
            return None, no_zone(self, zone)
        return self._route(self._q_cmd(), q_t, self.zones[zone], f"the {zone} zone")

    def route_to(self, q_t: Dict[str, float], what: str):
        """route() to any arm pose (12-15: the paddle handover's offer pose), not only a zone: the same checks on
        every leg. Returns (waypoints, None) or (None, the refusal)."""
        pos, _ = self.kin.fk(q_t)
        return self._route(self._q_cmd(), q_t, self.table.to_table(pos), what)

    def route_home(self, q_home: Dict[str, float]):
        """The way back (e.g. the travel tuck): the way in from q_home to where the arm is, reversed --
        the same checks on every leg (each is symmetric). Returns (waypoints, None) or (None, the refusal)."""
        q_now = self._q_cmd()
        pos, _ = self.kin.fk(q_now)
        legs, why = self._route(q_home, q_now, self.table.to_table(pos), "here")
        if legs is None:
            return None, why
        return list(reversed(legs[:-1])) + [dict(q_home)], None

    def _route(self, q0: Dict[str, float], q_t: Dict[str, float], z: np.ndarray, what: str):
        # an end already closer than the limits (e.g. a swing that ended with the arm near the body, 12-06:
        # the 60 fps run's arm stopped at -13 mm in the IK's body model and every later route was refused
        # from there): the route may not come any closer than its ends -- it can still leave
        need = min(ROUTE_CLEAR_M, self.table_distance(q0), self.table_distance(q_t)) - 1e-4
        self._gap_need = min(BODY_GAP_M, self.body_gap(q0), self.body_gap(q_t)) - 1e-4
        try:
            return self._route_search(q0, q_t, z, what, need)
        finally:
            self._gap_need = BODY_GAP_M

    def _route_search(self, q0, q_t, z, what: str, need: float):
        direct = self.leg(q0, q_t, need)
        if direct.ok:
            self.min_clear = (direct.table_clearance, direct.net_clearance)
            return [dict(q_t)], None
        last = GateResult(False, direct.reason, f"the way to {what}: {direct.detail}")
        via = self._via(q0, q_t, need)
        if via is not None:
            return via, None
        pos, R = self.kin.fk(q0)
        p0, n0 = self.table.to_table(pos), self.table.R @ R[:, 2]
        low_behind = p0[2] < STAGE_Z and p0[0] < STAGE_X
        for dx in (LIFT_X_STEPS if low_behind else (None,)):
            a = np.array([max(p0[0], STAGE_X), p0[1], max(p0[2], STAGE_Z)])  # out to the staging line (or straight up)
            a0 = a if dx is None else np.array([min(p0[0] + dx, STAGE_X), p0[1], a[2]])  # rise first
            b = np.array([STAGE_X, z[1], STAGE_Z])
            got, why = self._cartesian(q0, q_t, [p0, a0, a, b, z], n0, need, what)
            if got is not None:
                return got, None
            last = why
        staged = self._staged(q0, q_t, need)
        if staged is not None:
            return staged, None
        return None, last

    def _via(self, q0, q_t, need: float, tries: int = VIA_TRIES):
        """One joint-space via pose (each joint VIA_FRACS of its way from q0 to q_t), the least summed
        joint travel first. None if none of the cheapest `tries` passes."""
        d = np.array([q_t[j] - q0[j] for j in self.names])
        cands = []
        for w in itertools.product(VIA_FRACS, repeat=len(self.names)):
            w = np.array(w)
            if w.min() == w.max():  # the straight line itself
                continue
            cands.append((float(np.abs(w * d).max() + np.abs((1 - w) * d).max()), tuple(w)))
        cands.sort()
        for _, w in cands[:tries]:
            qv = {j: q0[j] + wj * (q_t[j] - q0[j]) for j, wj in zip(self.names, w)}
            if self._bad_pose(qv):
                continue
            gs = self._legs_ok([q0, qv, q_t], need)
            if gs is not None:
                return self._take([q0, qv, q_t], gs)
        return None

    def _staged(self, q0, q_t, need: float):
        """The joints in three groups, moved one group after the other (two via poses), the least summed
        travel first. Joints under one coupled rule (|j6| + |j7|) move in the same group: the line between
        two poses that keep the rule keeps it; moving one before the other may not (12-06: 1.921 > 1.92).
        ~3^6 shapes, up to ~1 min: only when everything above failed. None if no grouping passes."""
        d = np.array([q_t[j] - q0[j] for j in self.names])
        groups = [[i] for i in range(len(self.names))]
        for rule in self.kin.profile.safety_rules.sum_abs_max:
            idx = [self.names.index(j) for j in rule.joints if j in self.names]
            if len(idx) > 1:
                keep = [g for g in groups if not set(g) & set(idx)]
                groups = keep + [sorted({i for g in groups if set(g) & set(idx) for i in g})]
        cands = []
        for ga in itertools.product((0, 1, 2), repeat=len(groups)):
            a = [0] * len(self.names)
            for g, k in zip(groups, ga):
                for i in g:
                    a[i] = k
            cands.append((float(sum(np.abs(d * (np.array(a) == k)).max() for k in range(3))), tuple(a)))
        cands.sort()
        for _, a in cands:
            v1 = {j: q0[j] + (d[i] if a[i] == 0 else 0.0) for i, j in enumerate(self.names)}
            v2 = {j: q0[j] + (d[i] if a[i] <= 1 else 0.0) for i, j in enumerate(self.names)}
            nodes = [q0, v1, v2, dict(q_t)]
            nodes = [n for k, n in enumerate(nodes) if k == 0 or max(abs(n[j] - nodes[k - 1][j]) for j in self.names) > 1e-9]
            if len(nodes) < 4 or self._bad_pose(v1) or self._bad_pose(v2):  # a straight line or one via: tried already
                continue
            gs = self._legs_ok(nodes, need)
            if gs is not None:
                return self._take(nodes, gs)
        return None

    def _cartesian(self, q0, q_t, corners, n0, need: float, what: str):
        corners = [c for i, c in enumerate(corners) if i == 0 or np.linalg.norm(c - corners[i - 1]) > 1e-6]
        pts, normals = [], []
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
        qs, prev = [], q0
        for p, nn in zip(pts, normals):
            ok, q, _, _, problems = self.kin.solve(self.table.to_base(p), self.table.dir_to_base(nn), prev,
                                                   align_cost=0.05, angle_tol=60.0)
            if not ok:
                return None, GateResult(False, "out_of_reach", f"no arm pose on the way to {what} "
                                        f"(blade at {np.round(p, 2).tolist()}: {'; '.join(problems)})")
            g = self.leg(prev, q, need)
            if not g.ok:
                return None, GateResult(False, g.reason, f"the way to {what} (blade at {np.round(p, 2).tolist()}): {g.detail}")
            qs.append(q)
            prev = q
        g = self.leg(prev, q_t, need)
        if not g.ok:
            return None, GateResult(False, g.reason, f"the last leg to {what}: {g.detail}")
        qs.append(dict(q_t))
        return self._shortcut(q0, qs, need), None

    def _shortcut(self, q0, qs, need: float):
        """Fewer, straighter legs: from each kept pose, jump to the farthest later waypoint whose straight
        joint line still passes `leg` (IK every 4 cm wobbles the joints; the glide's time is set by the
        summed joint travel: 39 s -> ~10-28 s for tuck -> ready, 12-06)."""
        out, gs, cur, i = [q0], [], q0, 0
        while i < len(qs):
            j = len(qs) - 1
            g = self.leg(cur, qs[j], need)
            while not g.ok and j > i:  # j == i: the IK'd neighbour, which passed in _cartesian
                j -= 1
                g = self.leg(cur, qs[j], need)
            out.append(qs[j])
            gs.append(g)
            cur, i = qs[j], j + 1
        return self._take(out, gs)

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
