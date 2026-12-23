"""The rally in the twin: SimRobot (the G2, same safety checks as always) + the ping-pong scene (ball,
table, net, paddle) + the twin's eyes (30 Hz tracker) + a person who aims at the called zone.

The paddle in the ball scene follows the right arm: every servo tick its pose comes from the arm's
joints through PaddleKin (the same FK the planner uses) and the table frame. The ball scene keeps
its own 2 kHz clock, stepped to the robot's after each tick.

    tw = RallyTwin(seed=0)
    r = tw.rally.play_point("middle")   # the person hits once the paddle is set
    tw.truth                            # what the physics says happened (for tests)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import yaml

from roplay.rally.config import load_rally
from roplay.rally.geometry import TableFrame, clearances, table_distance, paddle_corners
from roplay.rally.paddle import PaddleKin
from roplay.rally.routine import Rally
from roplay.rally.safety_gate import SafetyGate
from roplay.rally.schemas import PersonPoint, RallyPhase
from roplay.rally.sim_launcher import Shot, SimHuman
from roplay.rally.tracker import SimBallTracker
from roplay.sim.ping_pong_scene import PingPongScene

CHUNK = 0.002  # ball-scene step between tracker captures
# The blade between ticks (12-13 fix, P2 diagnosis): each tick re-posed the blade at its new pose 2 ms after the
# last chunk had already put it there, so the scene measured zero velocity, and the next tick's first chunk (a
# re-pose at the same instant) kept it: for 2 ms of every 10 ms tick the published contact met a blade at rest
# (twin gentle c2.0: 9 of 17 returns that bounced on our half came off a "still" blade swinging at ~2 m/s).
# The rotation also jumped whole in each tick's first chunk (angular velocity 5x for 2 ms, 0 for 8). Now: no
# re-pose after the chunks, and the rotation is interpolated with the position. False = the old stepping
# (rally_eval --legacy-paddle-step: to reproduce results before 12-13).
PADDLE_STEP_FIX = True
VENUE = Path(__file__).resolve().parents[2] / "configs" / "venues" / "ping_pong_table.yaml"
# 12-14 (twin option person_from_landing): where a person's bat can meet the ball on their side (table frame, m):
# from over their half's back third to ~0.8 m behind their end line, up to ~0.15 m wider than the table, 0.08-0.6 m up
PERSON_HIT_X, PERSON_HIT_Y, PERSON_HIT_Z = (0.95, 2.2), (-0.9, 0.9), (0.08, 0.6)
TABLE_TOP_M = 0.76  # the venue table top over the floor (ping_pong_table.yaml table.height; ITTF)


@dataclass
class Truth:
    """One point as the physics saw it."""
    shot: Optional[Shot] = None
    touches: List[Tuple[float, str]] = field(default_factory=list)  # (robot time, geom)
    paddle_contact: Optional[np.ndarray] = None  # ball position at the first blade touch
    blade_centre: Optional[np.ndarray] = None
    contact_t: float = 0.0
    paddle_speed: float = 0.0  # m/s at contact
    paddle_peak: float = 0.0  # m/s: fastest measured blade speed while this ball was in play
    touch_x: List[Tuple[float, str, float]] = field(default_factory=list)  # (time, geom, ball x)


class SimPersons:
    """The person's tracked hand: at their end of the table unless a test puts it somewhere."""

    def __init__(self):
        self.hand = np.array([1.7, 0.0, 0.25])
        self.script: List[Tuple[float, float, np.ndarray]] = []  # (from, until, where)

    def points(self, now: float) -> List[PersonPoint]:
        where = next((p for a, b, p in self.script if a <= now < b), self.hand)
        return [PersonPoint(now, np.asarray(where, float), "hand")]


class RallyTwin:
    def __init__(self, seed: int = 0, y_off: Optional[float] = None, standoff: Optional[float] = None, aim_sigma: float = 0.03,
                 miss_rate: float = 0.0, serve_delay: float = 0.6, vel_override: Optional[float] = None,
                 profile: str = "agibot_g2_omnipicker", zones=None, camera_hz: Optional[float] = None,
                 controller_damping: bool = True, stand_name: str = "twin_stand", shots: Optional[dict] = None,
                 table_var: bool = False, contact: str = "soft", clear_cap: Optional[float] = None,
                 brake_accel: Optional[float] = None, posture: Optional[dict] = None, mount: Optional[dict] = None,
                 table_yaw: float = 0.0, table_h: Optional[float] = None, believed_table: Optional[TableFrame] = None,
                 belief_offset: Optional[Tuple[float, float, float]] = None):
        """contact: the ball scene's contact model -- "soft" (all results before 12-03) or "published"
        (roplay.sim.ping_pong_scene: Coulomb table, analytic rubber, published air; the person aims with
        the same physics). clear_cap: twin-only two caps instead of vel_override -- the profile's own
        cap stays the NEAR one, `clear_cap` (rad/s) is allowed while the (simulated, all-seeing) person
        watch has nobody inside the clear radius (roplay.robot.speed_cap); brake_accel overrides the
        profile's braking (rad/s^2, the 5 / 25 cases).
        posture: body / head / free-arm joints to stand in before play (run 5's player stance,
        roplay.rally.natural.stance_posture): moved there at the robot's own setup speed through SimRobot's
        checks, then frozen like today's torso -- the paddle IK, the gate and the body check all see it.
        None: today's stance.
        mount: run 6, the paddle mount (roplay.rally.mount): {"tilt": deg, "twist": deg, "offset": m, "model": "body" |
        "site"}; "body" puts the rigid paddle + adapter in the self-body check and its mass on the twin's gripper.
        None: today's massless paddle site, untilted.
        table_yaw / table_h (12-13, the setup step's twin test): the robot turned table_yaw rad (+ = left) at its spot,
        and a table top table_h m over the floor (default: the venue's 0.76). believed_table: where the robot *thinks*
        the table is (a self-calibration with its error): the planner, the gate, the zones and the ball eye's frame use
        it; the ball scene and every measured clearance stay on the true table. None: belief = truth (today).
        belief_offset (12-16, pp6-twinreal; with believed_table None): the robot believes its base sits (d standoff m,
        d y m, d yaw rad) off where it truly is: a table fit's error of a measured size (roplay.rally.twin_real)."""
        if clear_cap and vel_override:
            raise ValueError("clear_cap (two caps) or vel_override (one raised cap), not both")
        from roplay.embodiment.profile import load_profile
        from roplay.sim.robot import SimRobot

        stand = yaml.safe_load(VENUE.read_text())[stand_name]
        y_off = stand["y"] if y_off is None else y_off
        standoff = stand["standoff"] if standoff is None else standoff
        prof = load_profile(profile)
        setup_vel = prof.control.max_joint_vel_rad_s  # the walk-up tuck at the robot's own speed
        # twin_vel_override: the twin-only marker that lets the shared speed checks (profile.speed_ceiling) run this
        # simulated arm above HARD_CEILING_RAD_S; load_profile refuses it in any file and RealG2 refuses it outright
        if vel_override:  # twin-only: a faster simulated arm (the robot's profile file is never touched), without
            # NEAR's link-point limit (speed_caps.near_link_speed_m_s): a what-if about the arm, not a NEAR rule
            prof = prof.model_copy(update={
                "control": prof.control.model_copy(update={"max_joint_vel_rad_s": vel_override,
                                                            "twin_vel_override": float(vel_override)}),
                "speed_caps": prof.speed_caps.model_copy(update={"near_link_speed_m_s": None})})
        if clear_cap:  # twin-only: the CLEAR cap of this simulated arm (the NEAR one stays the profile's)
            prof = prof.model_copy(update={"control": prof.control.model_copy(update={
                "max_joint_vel_clear_rad_s": clear_cap, "twin_vel_override": float(clear_cap)})})
        self.cfg = load_rally(profile)
        self.mount_info = None
        if mount:  # run 6: twin-only paddle mount (the profile's rally block is never written)
            self.cfg = self.cfg.model_copy(update={
                "paddle_mount_deg": (float(mount.get("tilt", 0.0)), float(mount.get("twist", 0.0))),
                "paddle_mount_offset_m": float(mount.get("offset", 0.0)), "paddle_model": mount.get("model", "body"),
                "paddle_grip": mount.get("grip", "handle")})
            if mount.get("handle_box"):  # run 8: the measured handle (twin-only; the profile file is not written)
                self.cfg = self.cfg.model_copy(update={"paddle_handle_box_m": tuple(float(v) for v in mount["handle_box"])})
            if mount.get("paddle_out"):  # pp6: a grip that holds the handle elsewhere (the crosswise grip; twin-only)
                self.cfg = self.cfg.model_copy(update={"paddle_out_m": float(mount["paddle_out"])})
        # the robot walks up to the table with its arms in the travel tuck (as on the floor), so
        # nothing starts over the table; the rally takes the right arm from there
        from roplay.sim.view import TRAVEL

        self.robot = SimRobot(seed=seed, sensor_noise=False, profile=prof)
        self.robot.move_joints(list(TRAVEL), list(TRAVEL.values()), setup_vel)
        # SimRobot's default torso rests exactly on its safety margin (body joint 2 = 0.035 rad); after a
        # hold, SimRobot re-targets every joint at its measured angle, a hair under that margin, and
        # refuses every later command. Stand 2 cm inside it (setup, like the tuck; reported to the
        # arm/brain session as a SimRobot fix -- docs/research/ping_pong.md).
        j2 = "idx02_body_joint2"
        lo = prof.joints[j2][0] + prof.control.limit_margin_rad
        if self.robot.commanded_positions([j2])[0] < lo + 0.02:
            self.robot.move_joints([j2], [lo + 0.02], setup_vel)
        if posture:  # run 5: the player's stance (torso lean, head level, free arm), static during play
            self.robot.move_joints(list(posture), [float(v) for v in posture.values()], setup_vel)
        self.posture = dict(posture or {})
        self.robot.wait(0.5)  # settled, at the table
        if controller_damping:
            self._damping_in_controller(self.robot.profile.arms[self.cfg.arm].joints)
        if self.cfg.paddle_model == "body":  # run 6: the paddle + adapter's mass on the gripper (gravity, inertia, load)
            self.mount_info = self._add_payload()
        self.rng = np.random.default_rng(seed)
        body = self.robot.profile.groups["body"] + self.robot.profile.groups["head"]
        other = [j for a, s in self.robot.profile.arms.items() if a != self.cfg.arm for j in s.joints]
        frozen = {n: v for n, v in zip(body + other, self.robot.joint_positions(body + other))}
        self.kin = PaddleKin(self.robot.profile, self.cfg, frozen)
        base_z = float(self.robot.d.body(self.robot.profile.base_frame).xpos[2]) - (TABLE_TOP_M if table_h is None else table_h)
        self.table = TableFrame.behind_end(standoff=standoff, y=y_off, base_z=base_z, yaw=table_yaw)
        if believed_table is None and belief_offset is not None:
            ds, dy, dyaw = (float(v) for v in belief_offset)
            believed_table = TableFrame.behind_end(standoff=standoff + ds, y=y_off + dy, base_z=base_z, yaw=table_yaw + dyaw)
        self.belief = believed_table if believed_table is not None else self.table
        self.gate = SafetyGate(self.cfg, self.kin, self.belief)
        self.scene = PingPongScene(contact=contact)
        self.scene.park_ball()
        self.offset = self.robot.now() - self.scene.now()
        bx, by, byaw = self.robot.base_pose()
        head_base = self.robot.d.body("head_link3").xpos - np.array([bx, by, self.robot.d.body(self.robot.profile.base_frame).xpos[2]])
        truth = self.scene.ball_pos if believed_table is None else \
            (lambda: self.belief.to_table(self.table.to_base(self.scene.ball_pos())))  # the eye reports in the belief
        self.tracker = SimBallTracker(truth, self.belief.to_table(head_base), rate_hz=camera_hz or self.cfg.camera_rate_hz,
                                      latency_s=self.cfg.pipeline_latency_s, seed=seed + 1)
        self.persons = SimPersons()
        self.human = SimHuman(self.rng, aim_sigma=aim_sigma, miss_rate=miss_rate, mix=shots,
                              prm=self.scene.air if contact == "published" else None)
        if table_var:  # a different table: bounce Kz ~0.84-0.91, grip (spin kick) 0.15-0.35
            self.scene.set_table(float(self.rng.uniform(15, 40)), float(self.rng.uniform(0.15, 0.35)))
        self.serve_delay = serve_delay
        self.serve = True  # the person hits once the robot is READY
        self.rally_mode = False  # the person hits the robot's returns back
        self.rally_spread = 0.45  # m: how far left / right of the middle the person places their shots
        self._rehit_at: Optional[float] = None
        # intent (twin stand-in for reading the person -- a pose tracker on their stance / swing):
        # where they're aiming (y), +-intent_sigma m, intent_lead s before they hit. None: off.
        self.intent_sigma: Optional[float] = None
        self.intent_lead = 0.25
        self._next_target: Optional[np.ndarray] = None
        self._hint: Optional[Tuple[float, float]] = None  # (from robot time, y)
        self.next_shot: Optional[Shot] = None  # a test's own shot for the next point
        self.truths: List[Truth] = []
        self._ready_at: Optional[float] = None
        self._served = False
        self._point = 0
        self.min_table_clear = self.min_net_clear = float("inf")
        self.min_table_distance = float("inf")  # closest paddle corner to the table's body (finite at the zones)
        self.clear_samples = 0  # paddle poses sampled (every servo tick)
        self.paddle_peak = 0.0  # m/s: fastest measured blade-centre speed tick to tick (whole run)
        self.paddle_peak_play = 0.0  # ... while a ball is in play (READY / POINT), the swing / block itself
        self.rally = Rally(self.robot, self.kin, self.gate, self.cfg, self.tracker, self.belief, persons=self.persons,
                           on_tick=self.tick, vel_override=vel_override or clear_cap, zones=zones)
        if mount and not self.rally.zones:  # run 6: a tilted mount's zones may not solve from the tuck (a local IK)
            self._zones_from_other_seeds()
        if clear_cap:
            from roplay.robot.speed_cap import SpeedGovernor

            self.robot.speed_cap = SpeedGovernor.from_profile(
                self.robot.profile, self.gate.speed_watch(self.persons, covers_m=float("inf")), brake_accel=brake_accel)
        if self.posture:  # the swing library's cache key (a stance is another frozen body)
            self.rally.stance_tag = ",".join(f"{k}={v:.4f}" for k, v in sorted(self.posture.items()))
        self.rally.plan_wall_guard = False  # simulated clock: rally_play charges PLAN_LATENCY_S instead
        from roplay.rally.feedforward import TwinFeedforward

        self.rally.feedforward = TwinFeedforward(self.robot.m, self.robot.d, self.kin.joints)

    def _zones_from_other_seeds(self, tries: int = 40) -> None:
        """Run 6: the zones (blade points the arm can hold along the end line) from other IK seeds -- the tuck's
        arm family may not hold a tilted paddle's face. The widest span found wins; every point still passes the
        IK's checks and the gate (routine.zones_for, unchanged)."""
        from roplay.rally.routine import zones_for

        rng = np.random.default_rng(1234)
        prof, names = self.kin.profile, self.rally.names
        best = ({}, {})
        for _ in range(tries):
            seed = {j: float(rng.uniform(*prof.safe_range(j))) for j in names}
            z, q = zones_for(self.kin, self.gate, self.belief, seed)
            if len(z) > len(best[0]) or (z and len(z) == len(best[0]) and
                                         np.ptp([v[1] for v in z.values()]) > np.ptp([v[1] for v in best[0].values()])):
                best = (z, q)
            if len(best[0]) == 3:
                break
        self.rally.zones, self.rally._q_zone = best

    def _add_payload(self) -> dict:
        import mujoco

        from roplay.rally.mount import add_payload, summary

        m = self.robot.m
        side = "r" if self.cfg.arm == "right" else "l"
        tool = self.robot.profile.arms[self.cfg.arm].end_effector
        sid = m.site(f"{tool}_tcp").id
        body = m.body(int(m.site_bodyid[sid])).name
        Rs = np.zeros(9)
        mujoco.mju_quat2Mat(Rs, m.site_quat[sid])
        assert body == f"gripper_{side}_base_link", body
        info = add_payload(m, body, m.site_pos[sid].copy(), Rs.reshape(3, 3), self.cfg)
        info.update(summary(self.cfg))
        return info

    def head_pose_table(self) -> np.ndarray:
        """head_link3's pose in the table frame (4x4): where the head cameras look from."""
        d = self.robot.d
        bb = d.body(self.robot.profile.base_frame)
        hb = d.body("head_link3")
        Rbw = bb.xmat.reshape(3, 3)
        T = np.eye(4)
        T[:3, :3] = self.table.R @ Rbw.T @ hb.xmat.reshape(3, 3)
        T[:3, 3] = self.table.to_table(Rbw.T @ (hb.xpos - bb.xpos))
        return T

    def read_intent(self, sigma: float = 0.10, lead: float = 0.25) -> None:
        """Give the robot a read of the person's aim (twin stand-in for a pose tracker)."""
        self.intent_sigma, self.intent_lead = sigma, lead
        self.rally.intent = self.intent
        self._sync_paddle()

    def _damping_in_controller(self, joints) -> None:
        """The twin's arm damping (fitted 11-28, ~ the vendor's impedance kv) is the joint controller's
        D term: tau = kp (q_cmd - q) - kv qdot, and the motor's torque limit caps that sum. As a
        passive damper (roplay.sim.g2_model) the limit caps kp (q_cmd - q) alone, and the damper
        takes kv qdot on top: the wrist (18 N*m, kv 18) tops out at 1 rad/s however it's commanded.
        Below the limit the two are the same motion (the fit is unchanged); at swing speed only this
        one is the controller. Moved here for the rally's arm only (twin-side; reported to the
        model's owner -- docs/research/ping_pong.md section 9)."""
        m = self.robot.m
        for j in joints:
            dof, a = m.jnt_dofadr[m.joint(j).id], m.actuator(j).id
            kv = float(m.dof_damping[dof])
            if kv == 0.0:  # the shared model already has it in the controller (g2_model, 12-02)
                continue
            m.dof_damping[dof] = 0.0
            m.actuator_biasprm[a][2] = -kv

    # --- per tick ------------------------------------------------------------------------
    def _sync_paddle(self) -> None:
        """The paddle follows the arm's measured joints; its clearances are logged every tick (the
        truth the safety tests check, from what the arm really did, not what was planned). The ball
        scene moves it smoothly between ticks (`tick`): a swinging paddle must not jump into the ball."""
        q = dict(zip(self.kin.joints, self.robot.joint_positions(self.kin.joints)))
        pos, R = self.kin.fk(q)
        if getattr(self, "grip_slip", None) is not None:  # run 7 option: the paddle turned in the fingers (planner not told)
            pos, R = self.grip_slip.apply(pos, R)
        self.blade_prev = getattr(self, "blade", None)
        self.blade_R_prev = getattr(self, "blade_R", None)
        self.blade = self.table.to_table(pos)
        Rt = self.table.rot_to_table(R)
        self.blade_R = Rt
        corners = paddle_corners(self.blade, Rt, self.cfg)
        tc, nc = clearances(corners)
        self.min_table_distance = min(self.min_table_distance, table_distance(corners))
        self.clear_samples += 1
        self.min_table_clear = min(self.min_table_clear, tc)
        self.min_net_clear = min(self.min_net_clear, nc)
        if self.blade_prev is not None:
            sp = float(np.linalg.norm(self.blade - self.blade_prev) * self.rally.rate) if hasattr(self, "rally") else 0.0
            self.paddle_peak = max(self.paddle_peak, sp)
            if hasattr(self, "rally") and self.rally.phase in (RallyPhase.READY, RallyPhase.POINT):
                self.paddle_peak_play = max(self.paddle_peak_play, sp)
                if getattr(self, "truths", None):
                    self.truths[-1].paddle_peak = max(self.truths[-1].paddle_peak, sp)

    def tick(self, now: float) -> None:
        r = self.rally
        if r.points != self._point:  # a new point: last one's ball off the floor, the person gets ready
            self._point, self._ready_at, self._served = r.points, None, False
            self.scene.park_ball()
        if r.phase == RallyPhase.READY:
            if self._ready_at is None:
                self._ready_at = now
            if self.rally_mode and self.serve and not self._served and self._next_target is None and \
                    now - self._ready_at >= self.serve_delay - self.intent_lead:
                self._plan_target(now)
            if self.serve and not self._served and now - self._ready_at >= self.serve_delay:
                self._hit(None if self.rally_mode else (r.target if r.target is not None else r.zones[r.called]))
        self._sync_paddle()
        start, p0 = self.scene.now() + self.offset, self.blade_prev if self.blade_prev is not None else self.blade
        R0 = getattr(self, "blade_R_prev", None)
        turn = _rot_between(R0, self.blade_R) if PADDLE_STEP_FIX and R0 is not None else None
        span = max(now - start, 1e-9)
        stepped = False
        while self.scene.now() + self.offset < now - 1e-9:
            a = min(1.0, (self.scene.now() + self.offset + CHUNK - start) / span)
            R = self.blade_R if turn is None or a >= 1.0 else _rot_part(turn, a) @ R0
            self.scene.set_paddle(p0 + a * (self.blade - p0), R)
            self.scene.step(CHUNK)
            self.tracker.capture(self.scene.now() + self.offset)
            stepped = True
        if not (PADDLE_STEP_FIX and stepped):  # (after the chunks the blade is there already: no re-pose)
            self.scene.set_paddle(self.blade, self.blade_R)
        self._rally_person(now)
        if self.truths:
            tr = self.truths[-1]
            for t, g in self.scene.touches:
                tr.touches.append((t + self.offset, g))
                tr.touch_x.append((t + self.offset, g, float(self.scene.ball_pos()[0])))
                if g in ("blade", "handle") and tr.paddle_contact is None:
                    tr.paddle_contact = self.scene.ball_pos()
                    tr.blade_centre = self.blade.copy()
                    tr.contact_t = t + self.offset
                    tr.paddle_speed = float(np.linalg.norm(self.blade - self.blade_prev) * self.rally.rate) \
                        if self.blade_prev is not None else 0.0
            self.scene.clear_touches()

    # --- rally mode: the person hits the robot's returns back ----------------------------------
    def _rally_target(self):
        from roplay.rally.routine import READY_X

        return np.array([READY_X + self.rng.uniform(0.0, 0.25), self.rng.uniform(-self.rally_spread, self.rally_spread), 0.30])

    def _rally_person(self, now: float) -> None:
        """After the robot's return bounces on the person's half, they hit it back (re-launched
        from their end: the twin's person always gets to it)."""
        if not self.rally_mode or not self.truths:
            return
        tr = self.truths[-1]
        # run 7 (12-08): the person plays on only after a clean return (metrics.is_clean_return: the first table / net
        # touch after the robot's hit is their half); rally.judge "loose" = the rule before run 7 (any far-half bounce)
        from roplay.rally.metrics import is_clean_return, is_loose_return

        rule = is_loose_return if getattr(self.rally, "judge", "clean") == "loose" else is_clean_return
        if self._rehit_at is None and tr.paddle_contact is not None and rule(tr):
            self._rehit_at = now + 0.35
            self._plan_target(self._rehit_at - self.intent_lead)
        if self._rehit_at is not None and now >= self._rehit_at:
            self._rehit_at = None
            if getattr(self, "person_from_landing", False):  # 12-14 (twin option): the person meets the return where
                # it is now (after its bounce on their half), within where a person stands to hit it
                p = np.asarray(self.scene.ball_pos(), float)
                self._rehit_start = np.array([np.clip(p[0], *PERSON_HIT_X), np.clip(p[1], *PERSON_HIT_Y),
                                              np.clip(p[2], *PERSON_HIT_Z)])
            self._hit(None)

    def _plan_target(self, hint_from: float) -> None:
        """Rally mode: the person picks their next target now; with intent on, the robot may read a
        noisy version of it from `hint_from` on."""
        self._next_target = self._rally_target()
        if self.intent_sigma is not None:
            self._hint = (hint_from, float(self._next_target[1] + self.rng.normal(0, self.intent_sigma)))

    def intent(self, now: float) -> Optional[float]:
        """The person's aim (y, table frame) as a reader of their body would have it now, or None."""
        if self._hint is not None and now >= self._hint[0]:
            return self._hint[1]
        return None

    def _hit(self, zone_target) -> None:
        if zone_target is None:  # rally mode: anywhere the arm might reach
            zone_target = self._next_target if self._next_target is not None else self._rally_target()
            self._next_target, self._hint = None, None
        start = getattr(self, "_rehit_start", None)
        self._rehit_start = None
        shot = self.next_shot or (self.human.shot_at(zone_target) if start is None
                                  else self.human.shot_at(zone_target, start=start))
        self.next_shot = None
        self.scene.clear_touches()
        self.scene.launch(shot.start, shot.vel, shot.spin)
        self.truths.append(Truth(shot=shot))
        self._served = True

    @property
    def truth(self) -> Truth:
        return self.truths[-1]


def _rot_between(R0: np.ndarray, R1: np.ndarray):
    """The rotation R0 -> R1 (R1 = dR @ R0) as (unit axis, angle)."""
    dR = R1 @ R0.T
    ang = float(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
    ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
    nrm = float(np.linalg.norm(ax))
    return (ax / nrm, ang) if nrm > 1e-12 and ang > 1e-12 else None


def _rot_part(turn, a: float) -> np.ndarray:
    """Share `a` of the rotation `turn` (Rodrigues); identity for no turn."""
    if turn is None:
        return np.eye(3)
    k, ang = turn
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    th = a * ang
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)

