"""RealG2: the `Robot` interface on the real AgiBot G2 (runs ON the Thor, vendor GDK).

The brain's skills (`roplay.sim.skills.SimSkills`) run on it unchanged: like the twin, it carries a
MuJoCo model of the robot and its surroundings (`m`, `d`), here a *mirror*. Nothing is simulated in
it; it holds the robot's joints and fingers as last read and the scene as last measured (A1: a tape-measured
scene file; A2 on: the eyes), so the planner and the IK see what's around the arm.

Speeds (roplay.robot.speed_policy, docs/research/dynamic_speed.md): every cap from the profile. NEAR (the default:
control.max_joint_vel_rad_s, speed_caps.near_link_speed_m_s); under the operator-only session flag
(ROPLAY_OPERATOR_ONLY=1, read once here, loud) the class speeds up to the profile's top class, link points under
speed_caps.operator_link_speed_m_s, the Servo's ceiling raised to match (allow_session_cap, never above its
HARD_CEILING), and lookahead on by default (speed_classes.lookahead_above_rad_s). "0.3 rad/s" below = the cap in force.

What it adds on top of g2common.Servo (clamps, a step cap of 0.3 rad/s that keeps the step's
direction, measured start, gate check on every tick, dead-man + one-mover checks before a stream):
- the profile's safety checks before every command (`roplay.robot.safety`), the speed rule on the
  REQUESTED step (the same step_violations check as the twin, 0.3 rad/s + SPEED_TOL): a command
  that asks for more is refused, never silently slowed down; at NEAR also every link point's speed
  (`speed_caps.near_link_speed_m_s`, 0.25 m/s: FK of the step on the mirror, roplay.robot.speed_cap.link_violation;
  its cost per tick is in the receipt);
- optionally a tube around a rehearsed trajectory (`set_tube`): a command further than its radius
  from every rehearsed pose is refused (the real plan left what the twin checked);
- a PAUSE holds the arm *and the trajectory*: servo() blocks until RESUME (a gripper command waits
  too). The arm froze where it was (behind its command), so on RESUME it first goes back to the
  nearest rehearsed-path sample it was sent and replays the samples from there to the one it is
  asked for now -- on the planned path, never cutting across it -- then the trajectory carries on.
  The largest command-vs-plan gap of the run is in the receipt (`plan_gap_max_mrad`). STOP raises
  MotionStopped and lets go of the one-mover lock (the operator may RESET with home.py);
- only the arms are streamed unless torso motion is switched on (`torso=True`): torso joints in a
  command must stay where they are (within 2 mrad) and are not sent at all;
- `sees_truth = False`: the skills don't pretend to check results they can't see yet (A2 adds the
  eyes); after a release the mirror puts the item where it was let go;
- the base drives only when handed a `g2base.Base` (`base=`): then go_to_station / move_base_to /
  shift_base run the same trip as the twin on odometry (roplay.runtime.navigation.real_base),
  arms and wheels never moving together. Without it every base call refuses (demo 1).
- `motion=False` makes a read-only mirror (a rehearsal on the robot that won't move it): no
  dead-man, no lock, and every motion command refuses.
- each servo segment (one g2common.Servo stream) runs under servo_rt.SegmentGuard (GC off and the heap
  frozen, a 1 ms GIL switch interval; $ROPLAY_SERVO_RT) and ends with one line of its command gaps
  (p50 / p99 / max, ticks over 11 and 15 ms) in `moves` and the receipt (`servo_gaps`, `moves`);
- command lookahead (ROPLAY_LOOKAHEAD, default OFF; arm_lookahead.py, docs/research/arm_lookahead.md): a
  planned stream (timing.stream, a rehearsed replay) is sent ahead of its plan by the arm's fitted lag, so the
  arm itself follows the plan. servo(..., plan=) then checks the command as always (speed, link, range, tube)
  AND the plan pose against the tube; pauses / STOP hold where the arm is, exactly as without it.
- opt-in, default off (`use_vendor_limits`, user 12-12): an operator-mode gesture's play under the vendor's own
  per-joint limits (profile.vendor_joint_limits) with the vendor's contact detection on -- the speed rule per joint
  against its vendor limit instead of the one cap (no HARD_CEILING_RAD_S, no operator joint cap), no link-point limit
  (speed_cap.current_link_limit is None meanwhile), the Servo's ceiling per joint (Servo.allow_vendor_caps, which reads
  the contact detection itself). Only roplay.runtime.g2.gesture_player turns it on, after its interlock, and off again;
- a contact watch (contact_watch.ContactWatch, LOGGING ONLY) compares the measured joints with a lag
  model of the commands and the measured effort with the twin's torque in each tick's slack, and
  says per move whether a contact check *would have* stopped the arm (receipt `contact`).
- the vendor's contact detection guards every pick (pick_guard.PickGuard, `guard`; user 12-13; env ROPLAY_PICK_TRIP,
  default on): inside a pick span (`pick_span`: RehearsedSkills' pick / discard / place, rehearse.run_pick_place and
  recover) the vendor's motion control is read on every servo tick, before every gripper command and while a PAUSE
  holds (vendor_safety.TripWatch, as a gesture play does). A trip latches the gate to STOP, lets go of the arm and
  raises vendor_safety.ContactTrip ("tripped at <phase>"); every later command raises it again (nothing is sent)
  until the vendor's error is cleared and the gate opened again (RESET, START). The vendor payload follows the hand
  (the item's estimated mass from the lift to the drop, its centre in arm_*_end_link from the mirror: `_item_in_hand`;
  0 kg otherwise) with ROPLAY_PICK_TRIP=payload (the GDK call bound 12-13: pick_guard.GdkPayload; default off).

    with gdk() as g:
        robot = RealG2(g.Robot(), scene)
        # driving too: RealG2(g.Robot(), scene, base=g2base.Base(g, r, g.TF(), g.Pnc(), motion_gate, health))
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.embodiment.profile import HARD_CEILING_RAD_S, TWIN_MARKER, EmbodimentProfile, ParallelGripperSpec, load_profile
from roplay.robot.fake import LogEntry
from roplay.robot.interface import CameraFrame, EndEffectorState, Interrupted, LidarScan
from roplay.robot.safety import SafetyViolation, position_violations, step_violations
from roplay.runtime.g2 import arm_lookahead, arm_status, contact_watch, lead_adapt, profile_extra, servo_rt
from roplay.runtime.g2 import pick_guard
from roplay.runtime.g2.vendor_safety import ContactTrip
from roplay.robot import speed_policy
from roplay.robot.speed_cap import current_cap, current_link_limit, link_move_ticks, link_speed_for, link_violation
from roplay.robot.speed_cap import vendor_step_violations
from roplay.runtime.g2.swallowed import swallowed

HERE = os.path.dirname(os.path.abspath(__file__))
# --- safety constants (class A: code, never config; each pinned by tests/test_b4_runtime_audit.py) ---------------
TORSO_HOLD_TOL = 0.002  # A, rad: a torso joint in a command may differ this much from where it is
SPEED_TOL = 0.01  # A: a requested step may exceed the 0.3 rad/s rule by 1 % (rounding), never more
# A new stream whose first target is further than one tick from the last command (but within this): joined by a
# glide at JOIN_FRAC of the speed cap first, each step checked like any other, logged ("join"). Further: refused.
# Robot day 12-05: a voice-run hand-off from the replayed reach to the pre-grasp line asked the wrist 17 mrad in
# one tick (cap 3) and the 0.3 rad/s rule stopped the arm; the twin's own hand-offs are ~1 mrad.
JOIN_MAX_RAD = 0.05  # A
JOIN_FRAC = 0.5  # A
# The rehearsal tube (rad, worst joint): how far a command may be from the rehearsed path. TIGHTEN-ONLY (audit
# RT-13): $ROPLAY_TUBE_RAD / set_tube(rad=) may make it narrower, never wider than TUBE_RAD_MAX (a wider ask is
# refused loudly and the default kept)
TUBE_RAD_MAX = 0.10  # A


def tube_rad_from_env(env=None) -> float:
    """$ROPLAY_TUBE_RAD if it tightens the tube (0 < value <= TUBE_RAD_MAX), else TUBE_RAD_MAX (a wider or bad value
    is refused, loudly: a stale exported value must never make the tube meaningless)."""
    v = (os.environ if env is None else env).get("ROPLAY_TUBE_RAD", "")
    if not v:
        return TUBE_RAD_MAX
    try:
        r = float(v)
    except ValueError:
        r = float("nan")
    if not 0.0 < r <= TUBE_RAD_MAX:
        print(f"[real] ROPLAY_TUBE_RAD={v!r} refused: the tube only tightens (0 < rad <= {TUBE_RAD_MAX}); using "
              f"{TUBE_RAD_MAX}", file=sys.stderr, flush=True)
        return TUBE_RAD_MAX
    return r


TUBE_RAD = tube_rad_from_env()
NO_RECOVER = ("HalRefused", "OutOfRange", "MotionOwned", "MotionStopped", "SafetyViolation", "StaleJoints",
              "SceneRejected", "ContactTrip")
# --- timing / tolerances (not safety limits) --------------------------------------------------------------------
SYNC_S = 0.02  # s: the mirror re-reads the robot when its state is older than this
SETTLE_SPEED = 0.01  # rad/s: slower than this on every arm joint = settled
HEAD_FRAME_WAIT_S = 1.0  # s head_depth_frame waits for a frame newer than the newest at the arm's stop (~30 fps)
CONTINUE_RAD = 0.02  # a new servo stream continues from the last command when the arm is this close to it
# (WATCHDOG_S 0.015 removed (audit RT-23, it was dead): the HAL's command-gap watchdog is the profile's
# control.watchdog_gap_s; a tick later than (watchdog - servo period) is near it: tick_risk_s())
HIST_S = 3.0  # s of planned samples kept per stream to rejoin the path after a PAUSE (HIST_N ticks at the rate)
HIST_N = 300  # (= HIST_S at 100 Hz; RealG2 keeps round(HIST_S x the profile's servo rate))
REJOIN_TOL = 1e-4  # rad: a rejoin step counts as at its sample within this
REJOIN_MAX_S = 20.0  # s: a rejoin step that hasn't reached its sample by then moves on (logged)
GRIPPER_MOVE_S = 1.5  # a gripper command keeps the fingers moving about this long (the MOVING record)
# move_joints (a blocking min-jerk joint move; not the demo-1 pick path): minimum duration, min-jerk's peak / mean
# speed ratio, and how long it keeps holding the end pose after arriving
MOVE_MIN_S = 0.5
MINJERK_PEAK = 1.875
MOVE_HOLD_S = 0.3


def tick_risk_s(profile) -> float:
    """How late a servo tick may be before it is near the HAL watchdog: watchdog_gap_s minus one servo period (5 ms
    at 100 Hz / 15 ms; was the literal TICK_RISK_S = 0.005, audit RT-24)."""
    c = profile.control
    return max(0.0, float(c.watchdog_gap_s) - 1.0 / float(c.joint_servo_rate_hz))


TICK_RISK_S = 0.005  # (= tick_risk_s(G2 profile); kept for readers, RealG2 uses tick_risk_s)


class SceneRejected(SafetyViolation):
    """RealG2.check_scene refused a look's scene (S4): the mirror keeps the last good one; `why` is speakable."""


def _g2():
    """g2common + motion_gate (standalone modules next to this file; they import the GDK)."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import g2common
    import motion_gate

    return g2common, motion_gate


class RealG2:
    sees_truth = False

    def __init__(self, gdk_robot, scene, profile: EmbodimentProfile | str = "agibot_g2_omnipicker",
                 torso: bool = False, log=print, base=None, motion: bool = True):
        lookahead = arm_lookahead.setting()  # (a bad ROPLAY_LOOKAHEAD refuses here, before the lock is taken)
        self.g2, self.gate = _g2()
        self.motion = motion
        self.who = "RealG2 " + (os.path.basename(sys.argv[0] or "") or "motion")
        took = False
        if motion:  # before anything else: no dead-man or another mover means this process moves nothing
            self.gate.require_deadman()
            took = not self.gate.owns_motion()
            self.gate.own_motion(self.who)
        try:
            self._setup(gdk_robot, scene, profile, torso, log, base, lookahead)
        except BaseException:
            # nothing was built (a twin-only profile, an unhealthy robot, a stale twin model, a GDK read that
            # failed): a mover lock taken here must not outlive it -- in a long-lived process (voice) it would
            # lock out RESET's home.py. (A lock the process held before is left as it was.)
            if took:
                self.gate.release_motion()
            raise

    def _setup(self, gdk_robot, scene, profile, torso, log, base, lookahead) -> None:
        from roplay.sim.scene import build_scene

        motion = self.motion
        self.robot = gdk_robot
        self.profile = load_profile(profile) if isinstance(profile, str) else profile
        if getattr(self.profile.control, "twin_vel_override", None) is not None:  # a twin's in-memory what-if copy
            raise ValueError(f"RealG2 refuses a profile carrying {TWIN_MARKER} (twin-only: a simulated faster arm)")
        # the operator-only session flag (refuses without the profile's operator link limit)
        self.operator_only: bool = speed_policy.operator_only(self.profile, log=log)
        if os.environ.get(arm_lookahead.ENV) is None:  # unset: on whenever this session may run fast
            lookahead = speed_policy.lookahead_default(self.profile, self.operator_only)
            if lookahead:
                log(f"[real] lookahead on by default ({lookahead}, lead {speed_policy.lookahead_lead_s(self.profile) * 1e3:.0f} ms): "
                    f"the session cap is above {self.profile.speed_classes.lookahead_above_rad_s:g} rad/s")
        self.scene = scene
        self.torso = torso
        self.say_log = log
        self.log: List[LogEntry] = []
        self.reflex: Optional[Any] = None  # same hook as the twin: a reason holds and raises Interrupted
        self._t0 = time.monotonic()
        self._servo = None  # g2common.Servo for the joint set being streamed
        self._cmd: Dict[str, float] = {}  # last commanded position per joint
        self._joining = False  # inside servo()'s join glide (see JOIN_MAX_RAD)
        self.late: List[float] = []  # how late each servo tick was (s), over the whole run
        self.stops: List[Dict[str, Any]] = []  # every gate hold: how late it was seen, how far the arm went
        self.checked = 0  # commands that went through the safety checks
        self.violations: List[str] = []  # every command the checks refused
        self.top_speed = 0.0  # fastest commanded joint speed (rad/s, after the Servo), over the whole run
        self.req_top_speed = 0.0  # fastest REQUESTED joint speed (rad/s): what the motion code asked for
        self.clipped = 0  # servo ticks the Servo had to shorten (after a RESUME: the ease-in)
        self.plan_gap = 0.0  # largest distance (rad, worst joint) of a command from the planned samples
        self.tube: Optional[Dict[str, Any]] = None  # set_tube(): the rehearsed path the commands must stay near
        self.tube_max = 0.0  # largest distance (rad) of a requested pose from the tube's path
        self._req: Dict[str, float] = {}  # this stream's last requested sample per joint
        self._hist: List[List[float]] = []  # this stream's planned samples, newest last (for rejoining)
        self._off_plan = False  # the last tick held on the gate: rejoin the plan before going on
        self.rejoins: List[Dict[str, Any]] = []  # every RESUME: from how far, how many samples replayed
        self.on_slack: Optional[Any] = None  # called with the slack (s) after each servo command went out
        # $ROPLAY_EARLY_LOOK (cycle-time cut P6, default off; roplay.runtime.g2.early_look.ViewWatch): called with each
        # tick's (names, positions) after it went out; never raises. None: nothing called (as before)
        self.view_watch: Optional[Any] = None
        # command lookahead (arm_lookahead.setting(): None = off, the default): timing.stream / a rehearsed replay
        # send a planned stream ahead of its plan; servo(..., plan=) tube-checks the plan pose too
        self.lookahead: Optional[str] = lookahead
        # the lead (lead_adapt.LeadEstimator): the profile's values, learned online from clean streamed ticks and kept
        # per robot in $ROPLAY_DATA (ROPLAY_LEAD_FREEZE=1: the profile's, nothing learned). Only with lookahead on
        self.lead = None
        self._lead_prev: Optional[Tuple[List[str], List[float], Optional[List[float]], int, int]] = None
        if lookahead:
            self.lead = lead_adapt.LeadEstimator(self.profile.lookahead, self.profile.embodiment_id,
                                                 [j for a in self.profile.arms.values() for j in a.joints],
                                                 log=log, ceiling_s=arm_lookahead.TAU_MAX)
            log(f"[real] lookahead lead: {self.lead.source}" + (" (frozen)" if self.lead.frozen else ", adapting"))
        self.lead_max = 0.0  # largest command-minus-plan (rad, worst joint) a lookahead tick sent
        self.lead_ticks = 0  # ticks sent ahead of their plan
        # None (default): one speed cap, the profile's. A roplay.robot.speed_cap.SpeedGovernor (opt-in): the
        # speed rule uses its cap for this tick and the Servo's step cap follows it (still never above
        # g2common.Servo.ceiling(): MAX_VEL, or the operator-only session's, never HARD_CEILING); updated once per tick
        self.speed_cap: Optional[Any] = None
        # None (default): off. {joint: rad/s} while a gesture plays under the vendor's own limits (use_vendor_limits)
        self.vendor_caps: Optional[Dict[str, float]] = None
        self.cap_top = current_cap(self)  # the highest cap any tick was allowed
        self.rt = servo_rt.SegmentGuard()  # GC off / short GIL switch while a segment streams (servo_rt)
        self.moves: List[Dict[str, Any]] = []  # one per servo segment: its command gaps (servo_rt.gap_summary)
        self.contact: Optional[contact_watch.ContactWatch] = None  # logging only (contact_watch)
        if contact_watch.enabled():  # thresholds from the profile (twin numbers, unvalidated; logging only)
            lim = contact_watch.thresholds(self.profile)
            self.contact = contact_watch.ContactWatch(lambda: self.g2.joints(self.robot),
                                                      self.profile.speed_caps.tracking_lag_s,
                                                      self.profile.control.joint_servo_rate_hz, log=self.say_log,
                                                      limits=lim)
            log(f"[contact] watch on, LOGGING ONLY: track {lim['track_rad'] * 1e3:.0f} mrad, torque "
                f"{lim['torque_nm']:g} N*m (not on {', '.join(lim['torque_skip']) or 'no joint'}), {lim['n_ticks']} "
                f"ticks ({lim['source']}: {lim['provenance']})")
        # S7: the joint-state staleness check every Servo runs (g2common.Servo._check_fresh), from the profile
        rc, self.runtime_checks_source = profile_extra.section(self.profile, "runtime_checks")
        self.stale_s = profile_extra.stale_s(self.profile)
        self.stale_travel = float(rc["joint_state_stale_travel_rad"])
        self.tick_risk = tick_risk_s(self.profile)
        self.scene_checks, self.scene_checks_source = profile_extra.section(self.profile, "scene_checks")
        self.scene_report: Optional[Dict[str, Any]] = None  # the last check_scene result (S4)
        self.bin_absent: Optional[str] = None  # why the bin in the mirror isn't a real one (None: it was seen)
        self._scene_table: Optional[Tuple[float, float]] = None  # (near_x, height) of the last adopted eyes look
        self._ee_name_warned: set = set()
        # the per-tick link-point check's cost (s; its budget on the Thor is ~1 ms of the 10 ms tick)
        self.link_check_n, self.link_check_sum, self.link_check_max = 0, 0.0, 0.0
        # the console's live status (arm_status: read-only, written by a thread from the ticks' slack). Only the
        # process that moves the arm publishes (a read-only mirror would overwrite the mover's). The latest values of
        # numbers the checks compute anyway (the maxima above are over the run):
        self.status = arm_status.make_publisher() if motion else None
        self.status_extra: Optional[Any] = None  # () -> dict: the skills' side of the hand (arm_status.skills_extra)
        self._class_tag: Optional[Tuple[int, List[Tuple[int, str]], int]] = None  # tag_stream()
        self.tube_now = self.plan_gap_now = self.speed_now = self.lead_now = 0.0
        self.arm_joints = [j for a in self.profile.arms.values() for j in a.joints]
        self.torso_joints = list(self.profile.groups.get("body", []))
        self._setup_pick_guard(gdk_robot, log)
        self.health_before = self.health()
        if self.health_before:
            raise SafetyViolation("robot not healthy: " + "; ".join(self.health_before))
        names = list(self.profile.joints)
        now = dict(zip(names, self._read(names), strict=True))
        self.m, self._d = build_scene(scene, self.profile, joints=now)
        self._qadr = {self.m.joint(i).name: int(self.m.jnt_qposadr[i]) for i in range(self.m.njnt)}
        self._synced = -1.0
        self.drive = None
        if base is not None:
            from roplay.runtime.navigation.real_base import RealBase

            st = scene.robot_start
            self.drive = RealBase(self, base, (st.x, st.y, st.yaw))  # put down at the scene's start spot
        self.sync()
        self.base_z = float(self._d.body(self.profile.base_frame).xpos[2])
        self.publish_status()  # the speed mode this process runs, for the console from the start

    def _setup_pick_guard(self, gdk_robot, log) -> None:
        """The pick side of the vendor's contact detection (pick_guard; one setting, ROPLAY_PICK_TRIP, read here)."""
        s = dict(pick_guard.setting())
        if s.get("bad"):
            log(f"[real] {s['bad']}")
        port = None
        if s["payload"]:
            port, why = pick_guard.gdk_payload_port(gdk_robot, getattr(self.g2, "g", None))
            if port is None:
                s["payload_off"] = why
                log(f"[real] payload asked ({pick_guard.ENV}=payload) but OFF: {why}")
        motion = self.motion
        self.pick_trip = s
        open_dir = {n: (1.0 if e.open_command > e.closed_command else -1.0)
                    for n, e in self.profile.end_effectors.items() if isinstance(e, ParallelGripperSpec)}
        self.guard = pick_guard.PickGuard(gdk_robot, self.gate, log=log, record=self._record,
                                          scene_mass=self._item_mass, watch=s["watch"] and motion,
                                          port=port if motion else None, open_dir=open_dir, now=self.now,
                                          geometry=self._item_in_hand)
        if motion:
            log(f"[real] picks: the vendor's trip watch {'ON' if s['watch'] else 'OFF'}, payload "
                f"{'ON' if port is not None else 'OFF'} ({pick_guard.ENV}={s['raw'] or 'unset'})")
        if port is not None:  # whatever a previous process left: 0 kg (the hand is taken as empty at the start)
            for side in pick_guard.SIDES:
                self.guard._set(side, 0.0, "start")

    def _item_mass(self, item: str) -> Optional[float]:
        """An item's estimated mass (kg) as the scene has it now (the eyes' estimate), or None."""
        it = next((i for i in getattr(self.scene, "items", None) or [] if i.name == item), None)
        m = getattr(it, "mass", None) if it is not None else None
        return float(m) if m is not None else None

    def _item_in_hand(self, side: str, item: str, kg: float) -> Dict[str, Any]:
        """The held item's centre of mass and inertia in the arm's flange frame (arm_{l,r}_end_link: where the vendor
        hangs its payload link), for pick_guard's payload at a confirmed grasp's lift: the mirror synced to the joints
        now, the item where the mirror has it (the hand has just closed round it). A centre further than
        COM_MAX_FROM_TCP from the TCP is not in the hand (a stale look): the TCP point instead."""
        spec = self.profile.arms[side]
        it = next(i for i in self.scene.items if i.name == item)
        self.sync()
        m, d = self.m, self._d
        fl = m.body(spec.flange_frame).id
        R_fl = np.array(d.xmat[fl]).reshape(3, 3)
        p_fl = np.array(d.xpos[fl])
        bi = m.body(item).id
        R_it = np.array(d.xmat[bi]).reshape(3, 3)
        com = R_fl.T @ (np.array(d.xpos[bi]) - p_fl)
        try:
            tcp = R_fl.T @ (np.array(d.site_xpos[m.site(f"{spec.end_effector}_tcp").id]) - p_fl)
        except Exception:  # noqa: BLE001 -- (a model without the TCP site: the twin's number)
            tcp = np.array(pick_guard.TCP_IN_END_LINK)
        how = "the item's centre in the hand (mirror)"
        if float(np.linalg.norm(com - tcp)) > pick_guard.COM_MAX_FROM_TCP:
            how = (f"the TCP (the mirror's item centre is {np.linalg.norm(com - tcp) * 1e3:.0f} mm from it: "
                   f"not in the hand)")
            com = tcp
        inertia = pick_guard.inertia_of(it.shape, list(it.dims), kg, rot=R_fl.T @ R_it)
        return {"com": [round(float(v), 4) for v in com], "inertia": inertia, "how": how}

    def pick_span(self, what: str):
        """A pick span (context manager; pick_guard.PickGuard.span): the vendor's motion control watched from here on
        every tick until the span ends; a span ending by an exception sets the payload back to 0."""
        return self.guard.span(what)

    def on_activity(self, what: str) -> None:
        """The skills' activity changed (SimSkills.activity): names the phase a trip is said at, and starts the
        payload at a confirmed grasp's lift (pick_guard)."""
        self.guard.on_activity(what)

    def _trip_tick(self) -> None:
        """The vendor's motion control read once (pick_guard.PickGuard.tick: inside a pick span). A trip: the gate
        latched to STOP (as a gesture's trip), the arm let go, ContactTrip."""
        try:
            self.guard.tick()
        except ContactTrip as e:
            try:
                self.gate.stop(f"contact: {e}"[:200])
            except Exception as swx:  # noqa: BLE001 -- the log and the exception still say it
                swallowed("real: latch STOP after a contact trip", swx, every_s=0, error=True)
            self._stopped_by(e)
            self._let_go()
            raise

    # --- the mirror: the robot as it is now + the scene as last believed ---------------
    @property
    def d(self) -> mujoco.MjData:
        """The mirror's state, refreshed from the robot's readings (every joint and both grippers)
        when older than SYNC_S. The twin's d is its physics; this is the same thing, measured."""
        if self.now() - self._synced > SYNC_S:
            self.sync()
        return self._d

    def sync(self) -> None:
        from roplay.sim.mirror import set_robot_state

        js = {n: s["position"] for n, s in self.g2.joints(self.robot).items()}
        if getattr(self, "drive", None) is not None:
            self.drive.write_mirror(js)
        ee = {n: self.end_effector_state(n).position[0] for n in self.profile.end_effectors}
        set_robot_state(self.m, self._d, self.profile, js, ee)
        self._synced = self.now()

    # --- S4: is a look's scene sane enough to become the mirror? ------------------------------------------------
    def arm_reach(self) -> Dict[str, Tuple[np.ndarray, float]]:
        """{arm: (shoulder point (world), reach m)}: the arm's first joint's anchor in the mirror, and an upper bound
        of how far anything the arm carries can get from it -- the summed joint-to-joint lengths down the arm, the
        flange, and the farthest geom of the hand (its centre + bounding radius). From the model, not a number."""
        m, d = self.m, self._d
        out = {}
        for arm, spec in self.profile.arms.items():
            anchors = [np.array(d.xanchor[m.joint(j).id]) for j in spec.joints]
            flange = m.body(spec.flange_frame).id
            reach = sum(float(np.linalg.norm(b - a)) for a, b in zip(anchors, anchors[1:]))
            reach += float(np.linalg.norm(np.array(d.xpos[flange]) - anchors[-1]))
            tool = 0.0
            for g in range(m.ngeom):
                b = int(m.geom_bodyid[g])
                while b > flange:  # (a descendant's id is above its ancestor's in MuJoCo)
                    b = int(m.body_parentid[b])
                if b == flange:
                    tool = max(tool, float(np.linalg.norm(np.array(d.geom_xpos[g]) - d.xpos[flange])
                                       + m.geom_rbound[g]))
            out[arm] = (anchors[0], reach + tool)
        return out

    def check_scene(self, scene, taken_at: Optional[float] = None, need_bin: bool = True) -> Dict[str, Any]:
        """S4 (audit 12-08, RT-50): may this look's scene become the mirror? Read-only. Returns
        {"ok", "why" (speakable, None when ok), "problems" [...], "warnings" [...], "bin_absent" (why the scene's bin
        is not a real one, else None), "source"}. A problem refuses the scene (set_scene raises SceneRejected):

        - no table, or a table top outside profile scene_checks.table_height_m, a near edge outside table_near_x_m,
          or narrower than table_min_size_m (the 12-08 failure class: a clipped / wrong surface);
        - an item whose centre is off the table rectangle by more than item_off_table_m (it would float in the
          mirror) -- not an item the session knows is in the bin (`binned_*`, 12-15: it stands in the bin, and
          blocked every look after the first drop), (an item beyond every arm's reach, arm_reach + reach_margin_m, is only a warning since 12-09: real
          tables hold far items; the planner reach-checks the chosen item);
        - the bin a placeholder (rim narrower than bin_min_opening_m: the eyes' "none seen" stand-in) while one is
          needed: "I can't see the bin" (need_bin=False adopts it, marked absent: `bin_absent`);
        - `taken_at` (the look's frame time, time.time()) given: older than max_look_age_s, or older than the
          arm's last motion (motion_gate.last_motion_time: the table may have changed since);
        - a scene whose robot_start isn't the robot (the base doesn't drive here: RT-51).
        Warnings (logged, kept): the table top / near edge moved more than table_jump_warn_m since the last adopted
        look while the base stood still."""
        from roplay.sim.scene import is_binned

        c, problems, warnings = self.scene_checks, [], []
        bin_absent = None
        tables = getattr(scene.venue, "tables", None) or {}
        tb = tables.get("work") or (next(iter(tables.values())) if tables else None)
        if tb is None:
            problems.append("I can't see the table")
        else:
            lo, hi = c["table_height_m"]
            if not lo <= tb.height <= hi:
                problems.append(f"the table top reads {tb.height:.2f} m high (a work table is {lo:.2f}-{hi:.2f} m)")
            depth, length = tb.size
            if min(depth, length) < c["table_min_size_m"]:
                problems.append(f"the table reads only {depth * 100:.0f} x {length * 100:.0f} cm (a patch, not the table)")
            near_x = float(tb.to_world(0.0, 0.0)[0])
            nlo, nhi = c["table_near_x_m"]
            if not nlo <= near_x <= nhi:
                problems.append(f"the table's near edge reads {near_x:.2f} m ahead (expected {nlo:.2f}-{nhi:.2f} m)")
            cy, sy = math.cos(tb.pose.yaw), math.sin(tb.pose.yaw)
            off_m = float(c["item_off_table_m"])
            for it in scene.items:
                if is_binned(it.name):
                    continue  # (known to be in the bin: it stands on the bin's floor, not on the table)
                dx, dy = it.pos[0] - tb.pose.x, it.pos[1] - tb.pose.y
                u, v = cy * dx + sy * dy, -sy * dx + cy * dy
                off = max(abs(u) - depth / 2, abs(v) - length / 2)
                if off > off_m:
                    problems.append(f"{it.name} is {off * 100:.0f} cm off the table it should stand on")
            if self.drive is None and self._scene_table is not None:
                n0, h0 = self._scene_table
                jump = max(abs(near_x - n0), abs(tb.height - h0))
                if jump > c["table_jump_warn_m"]:
                    warnings.append(f"the table moved {jump * 100:.0f} cm since the last look (near edge "
                                    f"{n0:.3f} -> {near_x:.3f} m, top {h0:.3f} -> {tb.height:.3f} m) with the base still")
        b = scene.venue.bin
        opening = min(float(b.size[0]), float(b.size[1]))
        if opening < c["bin_min_opening_m"]:
            bin_absent = (f"no bin seen (the scene's bin is a {opening * 100:.0f} cm placeholder at "
                          f"x {b.pose.x:+.2f}, y {b.pose.y:+.2f})")
            (problems if need_bin else warnings).append("I can't see the bin" if need_bin else bin_absent)
        try:
            reach = self.arm_reach()
        except Exception as e:  # noqa: BLE001 -- a model without the arm's bodies: say so, don't guess
            reach = {}
            warnings.append(f"reach not checked ({type(e).__name__}: {e})")
        margin = float(c["reach_margin_m"])
        for it in scene.items if reach else ():
            if is_binned(it.name):
                continue  # (in the bin: not a pick)
            p = np.array(it.pos, dtype=float)
            dist = min(float(np.linalg.norm(p - s)) - r for s, r in reach.values())
            if dist > margin:
                # 12-09 (user decision): a warning, not a refusal. Real looks (20261204_124121) hold far items on the
                # table the robot isn't asked to pick (obj_1 at 37 cm past reach); refusing the whole scene for them
                # stopped every fetch. The planner still reach-checks the chosen item itself; the off-table /
                # table-size / near-edge checks above still catch wrong geometry. Future: drive toward such items.
                warnings.append(f"{it.name} reads {dist * 100:.0f} cm beyond the arms' reach (can't be picked from here)")
        if taken_at is not None:
            age = time.time() - float(taken_at)
            if age > c["max_look_age_s"]:
                problems.append(f"the look is {age:.0f} s old (max {c['max_look_age_s']:g} s)")
            try:
                lm = self.gate.last_motion_time()
            except Exception:  # noqa: BLE001 -- no record: nothing to compare
                lm = None
            moved = getattr(self.gate, "moved_since", None)  # ($ROPLAY_EARLY_LOOK's view-clear window: early_look.py)
            if lm is not None and float(taken_at) < lm and (moved is None or moved(float(taken_at), lm)):
                problems.append("the look is older than the arm's last motion (the table may have changed)")
        st = scene.robot_start
        if self.drive is None and max(abs(st.x), abs(st.y), abs(st.yaw)) > 1e-6:
            problems.append(f"the scene puts the robot at ({st.x:.2f}, {st.y:.2f}, {st.yaw:.2f}), not at its base frame")
        return {"ok": not problems, "why": "; ".join(problems) or None, "problems": problems, "warnings": warnings,
                "bin_absent": bin_absent, "source": self.scene_checks_source}

    def set_scene(self, scene, taken_at: Optional[float] = None, need_bin: bool = True) -> None:
        """A new eyes look of the table, mid-session: the mirror is rebuilt around it at the joints as
        they are now (the items as seen; the robot as measured). The safety counters, the tube and the
        motion lock carry on: this is the same robot, seeing the table again. check_scene first (S4): a scene
        with a problem raises SceneRejected (speakable `why`) and the mirror keeps the last good scene."""
        from roplay.sim.scene import build_scene

        rep = self.check_scene(scene, taken_at=taken_at, need_bin=need_bin)
        self.scene_report = rep
        self._record("scene_check", ok=rep["ok"], problems=rep["problems"], warnings=rep["warnings"],
                     bin_absent=rep["bin_absent"])
        for w in rep["warnings"]:
            self.say_log(f"[real] scene check WARNING: {w}")
        if not rep["ok"]:
            self.say_log(f"[real] scene REFUSED (the mirror keeps the last good look): {rep['why']}")
            raise SceneRejected(rep["why"])
        self.bin_absent = rep["bin_absent"]
        names = list(self.profile.joints)
        now = dict(zip(names, self._read(names), strict=True))
        self.m, self._d = build_scene(scene, self.profile, joints=now)
        self.scene = scene
        self._qadr = {self.m.joint(i).name: int(self.m.jnt_qposadr[i]) for i in range(self.m.njnt)}
        self._synced = -1.0
        self.sync()
        tb = scene.venue.tables.get("work") or next(iter(scene.venue.tables.values()))
        self._scene_table = (float(tb.to_world(0.0, 0.0)[0]), float(tb.height))
        self._record("scene", items=[it.name for it in scene.items], bin="absent" if self.bin_absent else "seen")
        self.publish_status()

    # --- twin-compatible helpers ---------------------------------------------------
    @property
    def venue(self):
        return self.scene.venue

    def _record(self, kind: str, **data: Any) -> None:
        self.log.append(LogEntry(self.now(), kind, data))

    def entries(self, kind: str) -> List[LogEntry]:
        return [e for e in self.log if e.kind == kind]

    def advance(self, dt: float) -> None:
        self.wait(dt)

    def settle_time(self, speed: float = SETTLE_SPEED, limit: float = 0.6) -> float:
        """Wait until the arms stop moving (or `limit` s); returns how long that took."""
        t0 = time.monotonic()
        prev = self._read(self.arm_joints)
        while time.monotonic() - t0 < limit:
            time.sleep(0.05)
            q = self._read(self.arm_joints)
            if max(abs(a - b) for a, b in zip(q, prev, strict=True)) / 0.05 < speed:
                break
            prev = q
        return time.monotonic() - t0

    def sees_in_hand(self, arm: str, extents) -> Optional[bool]:
        """Ask the head depth camera whether something hangs in the `arm` hand (the fingers can't tell
        for a soft or barely-pinched item: they never stall). None = can't tell (the fingers' verdict
        stands). Off unless ROPLAY_IN_HAND=1: it draws the twin's robot, which needs an off-screen GL
        context on the Thor (none yet: it crashed a run, 2026-12-01). Never raises."""
        if os.environ.get("ROPLAY_IN_HAND") != "1":
            return None
        try:
            from roplay.perception.in_hand import InHand

            g = self.g2.g
            if getattr(self, "_in_hand", None) is None:
                self._in_hand = InHand(self.profile)
            self.wait(0.3)  # a frame from after the arm stopped
            img = self.head_camera().get_latest_image(g.CameraType.kHeadDepth, 2000)
            depth = np.frombuffer(bytes(img.data), np.uint16)
            if depth.size == img.height * img.width:
                depth = depth.reshape(img.height, img.width)
            else:
                import cv2

                depth = cv2.imdecode(np.frombuffer(bytes(img.data), np.uint8), cv2.IMREAD_UNCHANGED)
            js = {n: s["position"] for n, s in self.g2.joints(self.robot).items()}
            widths = {n: self.profile.end_effectors[n].width_for_command(self.end_effector_state(n).position[0])
                      for n in self.profile.end_effectors}
            res = self._in_hand.check(depth, js, arm, extents, widths=widths)
            out = os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "a1",
                               time.strftime("in_hand_%Y%m%d_%H%M%S.npz"))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            np.savez_compressed(out, depth=depth, joints=json.dumps(js), widths=json.dumps(widths), arm=arm,
                                extents=np.asarray(extents, float))
            res["frame"] = out
        except Exception as e:  # noqa: BLE001 -- can't tell; never take the run down
            self._record("in_hand_check", error=f"{type(e).__name__}: {e}")
            return None
        self._record("in_hand_check", **res)
        return bool(res["held"])

    def head_camera(self):
        """This process's one GDK Camera for the head colour + depth (opened on first use, as console/feed.py opens
        its groups; never closed: close_camera could stop it for every process). Shared by the in-hand check and the
        sight lane's frames (roplay.runtime.g2.head_feed): never a second Camera in this process."""
        if getattr(self, "_cam", None) is None:
            g = self.g2.g
            self._cam = g.Camera([g.CameraType.kHeadColor, g.CameraType.kHeadDepth])
        return self._cam

    @property
    def cam_lock(self):
        """One read at a time on head_camera() (the sight lane's HeadFeed takes the same lock: head_feed.real_feed)."""
        if getattr(self, "_cam_lock", None) is None:
            import threading

            self._cam_lock = threading.Lock()
        return self._cam_lock

    def head_depth_frame(self, wait_s: float = HEAD_FRAME_WAIT_S):
        """The drop check's frame (roplay.perception.drop_check.Frame: head depth uint16 mm + all joints), read from
        this process's own head Camera -- no capture_view.py subprocess (12-15 Thor: 1.6-3.0 s each, the frame after
        the drop on every item's critical path). Taken as capture_view takes its shot: after any head move by
        another process (motion_gate.wait_head), once the arms are still (settle_time), and a frame newer than the
        newest one at that moment (one the camera made after the arm stopped). None: not possible here (no camera,
        a read failed, no new frame within `wait_s`) -- the caller takes the subprocess capture as before."""
        try:
            from roplay.perception.drop_check import Frame

            self.gate.wait_head(gate=False)
            self.settle_time()
            g = self.g2.g
            cam = self.head_camera()
            t_end = time.monotonic() + wait_s
            with self.cam_lock:
                first = cam.get_latest_image(g.CameraType.kHeadDepth, 200)
                stamp0 = None if first is None else int(first.timestamp_ns)
                im = None
                while time.monotonic() < t_end:
                    im = cam.get_latest_image(g.CameraType.kHeadDepth, 100)
                    if im is not None and stamp0 is not None and int(im.timestamp_ns) != stamp0:
                        break
                    im = None
                    time.sleep(0.005)
                if im is None:
                    self._record("head_frame", ok=False, why=f"no new head depth frame in {wait_s:.1f} s")
                    return None
                js = {n: float(s["position"]) for n, s in self.g2.joints(self.robot).items()
                      if s.get("position") is not None}
            depth = np.frombuffer(bytes(im.data), np.uint16)
            if depth.size == im.height * im.width:
                depth = depth.reshape(im.height, im.width).copy()
            else:
                import cv2

                depth = cv2.imdecode(np.frombuffer(bytes(im.data), np.uint8), cv2.IMREAD_UNCHANGED)
            if depth is None or depth.ndim != 2 or not js:
                self._record("head_frame", ok=False, why="the depth frame or the joints didn't decode")
                return None
            return Frame(depth.astype(np.uint16, copy=False), js, time.time())
        except Exception as e:  # noqa: BLE001 -- the subprocess capture is the fallback, never a crash
            self._record("head_frame", ok=False, why=f"{type(e).__name__}: {e}")
            return None

    def snap_head_color(self, tag: str) -> Optional[str]:
        """One head colour frame saved as $ROPLAY_DATA/grip_trials/snaps/<time>_<tag>.jpg (the grip trials' picture of
        the hand at the top of the lift). A label only: never raises, None when there's no frame."""
        try:
            import cv2

            g = self.g2.g
            img = self.head_camera().get_latest_image(g.CameraType.kHeadColor, 2000)
            raw = np.frombuffer(bytes(img.data), np.uint8)
            if raw.size == img.height * img.width * 3:
                bgr = cv2.cvtColor(raw.reshape(img.height, img.width, 3), cv2.COLOR_RGB2BGR)
            else:
                bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            out = os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "grip_trials", "snaps",
                               time.strftime("%Y%m%d_%H%M%S_") + tag + ".jpg")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            cv2.imwrite(out, bgr)
            try:  # the depth frame + joints + gripper widths beside it: the left-behind check reads them afterwards
                dimg = self.head_camera().get_latest_image(g.CameraType.kHeadDepth, 2000)
                depth = np.frombuffer(bytes(dimg.data), np.uint16)
                if depth.size == dimg.height * dimg.width:
                    depth = depth.reshape(dimg.height, dimg.width)
                else:
                    depth = cv2.imdecode(np.frombuffer(bytes(dimg.data), np.uint8), cv2.IMREAD_UNCHANGED)
                js = {n: s_["position"] for n, s_ in self.g2.joints(self.robot).items()}
                widths = {n: self.profile.end_effectors[n].width_for_command(self.end_effector_state(n).position[0])
                          for n in self.profile.end_effectors}
                np.savez_compressed(out[:-4] + ".npz", depth=depth, joints=json.dumps(js), widths=json.dumps(widths))
            except Exception as e:  # noqa: BLE001 -- a label
                self._record("snap_failed", why=f"depth: {type(e).__name__}: {e}")
            return out
        except Exception as e:  # noqa: BLE001 -- a label, never a reason to stop
            self._record("snap_failed", why=f"{type(e).__name__}: {e}")
            return None

    def believe_item_at(self, item: str, bottom_world, yaw: Optional[float] = None) -> None:
        """Mirror only: the item now stands with its bottom centre at this point (where it was let go,
        or where the eyes saw it again), turned to `yaw` about the vertical if given."""
        it = next(i for i in self.scene.items if i.name == item)
        h = it.dims[1] if it.shape == "cylinder" else it.dims[2]
        adr = int(self.m.jnt_qposadr[self.m.body(item).jntadr[0]])  # its free joint: x y z, then the quaternion
        self._d.qpos[adr:adr + 3] = [bottom_world[0], bottom_world[1], bottom_world[2] + h / 2]
        if yaw is not None:
            self._d.qpos[adr + 3:adr + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        mujoco.mj_kinematics(self.m, self._d)

    # --- reading -------------------------------------------------------------------
    def _read(self, names: Sequence[str]) -> List[float]:
        return self.g2.positions(self.robot, list(names))

    def now(self) -> float:
        return time.monotonic() - self._t0

    def health(self) -> List[str]:
        return self.g2.health(self.robot)

    def wait(self, dt: float) -> None:
        if dt > 0:
            time.sleep(dt)

    def joint_positions(self, names: Sequence[str]) -> List[float]:
        return self._read(names)

    def joint_efforts(self, names: Sequence[str]) -> List[Optional[float]]:
        """Each joint's measured torque (the GDK's `effort`, N*m; None where it reports none). A read only:
        the payload weighing (roplay.motion.payload) takes it in holds the plan already has."""
        js = self.g2.joints(self.robot)
        return [None if js.get(n, {}).get("effort") is None else float(js[n]["effort"]) for n in names]

    def commanded_positions(self, names: Sequence[str]) -> List[float]:
        missing = [n for n in names if n not in self._cmd]
        meas = dict(zip(missing, self._read(missing), strict=True)) if missing else {}
        return [self._cmd.get(n, meas.get(n)) for n in names]

    # --- arms ------------------------------------------------------------------------
    def _split(self, names: Sequence[str], positions: Sequence[float]) -> Tuple[List[str], List[float]]:
        """Drop torso joints that stay put; refuse any that would move (unless torso is on)."""
        out_n, out_q, hold = [], [], []
        for n, q in zip(names, positions, strict=True):
            if n in self.torso_joints and not self.torso:
                hold.append((n, q))
                continue
            if n not in self.arm_joints and n not in self.torso_joints:
                self._refuse(f"{n}: only arm (and torso, when on) joints are streamed")
            out_n.append(n)
            out_q.append(q)
        if hold:
            now = dict(zip([n for n, _ in hold], self._read([n for n, _ in hold]), strict=True))
            moved = [f"{n} {q - now[n]:+.3f}" for n, q in hold if abs(q - now[n]) > TORSO_HOLD_TOL]
            if moved:
                self._refuse("torso motion is off but the command moves it: " + ", ".join(moved))
        return out_n, out_q

    def _need_motion(self) -> None:
        """Before any command that moves the robot: this mirror may move it, and the lock is ours."""
        if not self.motion:
            self._refuse("this RealG2 is read-only (motion=False): nothing is sent")
        busy = getattr(self, "base_busy", None)  # (12-14, nav_lane: the base's job name while it drives, else None)
        if busy is not None and (job := busy()):
            self._refuse(f"the base is driving ({job}): arms and wheels take turns (moves_arms_while_driving = False)")
        if not self.gate.owns_motion():  # given up after a stop: take it again, or refuse
            self.gate.own_motion(self.who)
        if self.gate.head_busy() is not None:  # (12-11) an eyes look's head still turning back: wait for it
            try:
                waited = self.gate.wait_head()
            except self.gate.MotionStopped as e:
                self._refuse(str(e))
            self.say_log(f"[real] waited {waited:.1f} s for the head to come back before moving")

    def servo(self, names: Sequence[str], positions: Sequence[float],
              plan: Optional[Sequence[float]] = None) -> None:
        """Stream one tick to `positions`. `plan` (lookahead on: timing.stream / a rehearsed replay): the planned
        pose for this tick when `positions` is sent ahead of it; every check below runs on `positions` (what is
        sent) as always, and the tube also checks `plan`."""
        self.guard.before_command()  # (a latched vendor trip: refused before anything, the same ContactTrip)
        self._need_motion()
        plan_of = None if plan is None else dict(zip(names, plan, strict=True))
        names, positions = self._split(names, positions)
        if not names:
            return
        self.checked += 1
        target = dict(zip(names, positions, strict=True))
        plan_t = None if plan_of is None else {n: plan_of[n] for n in names}
        if bad := position_violations(self.profile, target):
            self._refuse("; ".join(bad))
        # the speed rule on what was ASKED (the Servo would only ever shorten it): against this stream's
        # last requested sample, or where the command stands for a new stream -- the twin's own check
        first = self._servo is None or self._servo.names != list(names)
        prev = dict(zip(names, self.commanded_positions(names), strict=True)) if first else self._req
        rate = self.profile.control.joint_servo_rate_hz
        if first and not self._joining:
            cap = min(current_cap(self), HARD_CEILING_RAD_S) / rate
            jump = max(abs(target[n] - prev[n]) for n in names)
            lv = current_link_limit(self)
            ls = link_speed_for(self) if lv else None
            link = ls.step(list(names), [prev[n] for n in names], [target[n] for n in names], self._d.qpos) if ls else 0.0
            if (cap * (1.0 + SPEED_TOL) < jump or (lv and link > lv / rate * (1.0 + SPEED_TOL))) and jump <= JOIN_MAX_RAD:
                worst = max(names, key=lambda n: abs(target[n] - prev[n]))
                self._record("join", mrad=round(jump * 1e3, 1), joint=worst)
                self.say_log(f"[real] joining a new move {jump * 1e3:.1f} mrad from the last command ({worst}) at "
                         f"{JOIN_FRAC:.0%} of the speed cap")
                n_steps = math.ceil(max(jump / (JOIN_FRAC * cap), link / (JOIN_FRAC * lv / rate) if lv else 0.0))
                self._joining = True
                try:
                    for k in range(1, n_steps):
                        a = k / n_steps
                        self.servo(list(names), [prev[n] + a * (target[n] - prev[n]) for n in names])
                finally:
                    self._joining = False
                first, prev = False, self._req
        self.req_top_speed = max(self.req_top_speed, max(abs(target[n] - prev[n]) for n in names) * rate)
        gov = self.speed_cap
        # (the governor's this tick, the operator-only session's, else the NEAR cap), at the bare code ceiling whatever
        # the profile says (profile.speed_ceiling's twin lift never reaches the real robot)
        lim = min(current_cap(self), HARD_CEILING_RAD_S)
        vc = self.vendor_caps
        if vc is not None:  # (use_vendor_limits: each joint under its own vendor limit, no one cap, no hard ceiling)
            lim = max(float(vc.get(n, 0.0)) for n in names)
            if bad := vendor_step_violations(vc, prev, target, (1.0 + SPEED_TOL) / rate):
                self._refuse("requested faster than the vendor's per-joint limits: " + "; ".join(bad))
        elif bad := step_violations(self.profile, prev, target, (1.0 + SPEED_TOL) / rate, lim):
            self._refuse(f"requested faster than the {lim:g} rad/s rule: " + "; ".join(bad))
        # the link-point speed at NEAR (speed_caps.near_link_speed_m_s): FK of the step on the mirror's model,
        # an extra check (the joint rule above stays as it is); refused, never slowed down
        t_fk = time.perf_counter_ns()
        why = link_violation(self, list(names), [prev[n] for n in names], [target[n] for n in names], 1.0 / rate,
                             SPEED_TOL)
        took = (time.perf_counter_ns() - t_fk) * 1e-9
        self.link_check_n, self.link_check_sum = self.link_check_n + 1, self.link_check_sum + took
        self.link_check_max = max(self.link_check_max, took)
        if why:
            self._refuse("requested faster than the link-point rule: " + why)
        self.cap_top = max(self.cap_top, lim)
        if self.tube is not None:
            self._check_tube(target)
            if plan_t is not None:
                self._check_tube(plan_t)
        if plan_t is not None:
            self.lead_ticks += 1
            self.lead_now = max(abs(target[n] - plan_t[n]) for n in names)
            self.lead_max = max(self.lead_max, self.lead_now)
        if self.reflex is not None and (why := self.reflex(self.now())):
            self.end_servo()
            self._record("interrupted", why=why)
            self.say_log(f"[real] arm STOPPED by the reflex hook: {why}")  # S8: who/what stopped the arm
            raise Interrupted(why, self.now())
        try:
            if first:
                self.end_servo()
                self._servo = self.g2.Servo(self.robot, names, max_vel=speed_policy.near_cap(self.profile),
                                            rate=rate)
                self._servo.stale_s, self._servo.stale_travel = self.stale_s, self.stale_travel  # (profile)
                self._servo.on_slack = self._slack
                self._segment_start(self._servo)
                prev_cmd = [self._cmd.get(n) for n in names]
                if None not in prev_cmd and max(abs(a - b) for a, b in zip(prev_cmd, self._servo.cmd, strict=True)) < CONTINUE_RAD:
                    # carry on from the last command, not from the measured joints: a moving arm trails its
                    # command by a few mrad, and a fresh stream from there plus a full step was a jump
                    # above the speed cap (twin, 2026-12-01: 4.3 mrad in one 10 ms tick, cap 3)
                    self._servo.cmd = self._servo._clamp(prev_cmd)
                    self._servo.prev_cmd = list(self._servo.cmd)
            sv = self._servo
            if not self.rt.depth:  # (rt_idle() between tools let go of it; the same stream goes on)
                self._seg_rt = self.rt.enter()
            if vc is not None:
                want = tuple(float(vc[n]) for n in sv.names)
                if getattr(sv, "_vendor_set", None) != want:
                    sv.allow_vendor_caps(list(want))  # (it reads the vendor's contact detection itself)
                    sv._vendor_set = want
            elif self.operator_only and gov is None and getattr(sv, "_session_set", None) != lim:
                sv.allow_session_cap(lim)  # (the session's top class speed; the Servo keeps its HARD_CEILING)
                sv._session_set = lim
            if gov is not None or self.operator_only:  # the Servo's step cap follows the tick's (never above its ceiling)
                sv.max_step = min(lim, sv.ceiling()) / rate
            q = list(positions)
            if self._hold_while_paused() or self._off_plan:  # (a pause seen only inside the last tick too)
                self._off_plan = False
                self._rejoin(sv, q)
            sv.send(q)
            self._after_send(sv, q)
            if self.view_watch is not None:
                self.view_watch.tick(sv.names, sv.cmd)
            self._off_plan = sv.held is not None  # this tick held: the command is off the plan now
            self._trip_tick()  # (inside a pick span: the vendor's motion control, every tick)
        except self.gate.MotionStopped as e:
            self._stopped_by(e)
            self._let_go()
            raise
        except BaseException:
            # anything else out of the stream (the GDK, a KeyboardInterrupt, ...): what was commanded is left as
            # it is (the caller decides about the stream), but the GC and the GIL switch interval go back now --
            # the guard must not outlive the tick when nobody calls end_servo() or rt_idle() after this
            self.rt_idle()
            raise
        self._req = target
        if gov is not None:
            gov.update(self.now())  # the cap for the next tick
        self._hist.append(q)
        keep = max(1, round(HIST_S * rate))
        if len(self._hist) > keep:
            del self._hist[: len(self._hist) - keep]

    def _hold_while_paused(self) -> bool:
        """PAUSE: hold where the arm is (the stream stays alive for the HAL watchdog) until the gate
        opens; STOP raises MotionStopped. True if it held."""
        held = False
        while (st := self.gate.state()) is not None and st[0] == "pause":
            held = True
            if self._servo is not None:
                self._servo.send(self._servo.cmd)  # holds where the arm is; the trajectory waits
                self._trip_tick()
            else:
                time.sleep(0.01)
        return held

    def _rejoin(self, sv, q: List[float]) -> None:
        """After a PAUSE the command stands where the arm froze (behind where it was sent). Go back onto
        the planned path at its nearest sample, then replay the samples from there to `q`, so every
        command lies on the path the motion code planned (and the rehearsal checked)."""
        pts = np.array(self._hist + [q], dtype=float)
        c0 = np.array(sv.cmd, dtype=float)
        d = np.max(np.abs(pts - c0), axis=1)
        i = int(np.argmin(d))
        self.rejoins.append({"from_mrad": round(float(d[i]) * 1e3, 1), "replayed": int(len(pts) - 1 - i),
                             "t": round(self.now(), 2)})
        n_max = max(1, round(REJOIN_MAX_S * sv.rate))
        for s in pts[i:]:
            want = [float(v) for v in s]
            for _ in range(n_max):  # <= REJOIN_MAX_S per sample; it is a few mrad away
                if max(abs(a - b) for a, b in zip(sv.cmd, want, strict=True)) < REJOIN_TOL:
                    break
                self._hold_while_paused()
                sv.send(want)
                self._after_send(sv, want)
                self._trip_tick()
            else:  # (audit RT-47: it used to move on silently)
                off = max(abs(a - b) for a, b in zip(sv.cmd, want, strict=True))
                self.say_log(f"[real] rejoin: a sample not reached in {REJOIN_MAX_S:.0f} s ({off * 1e3:.1f} mrad off); "
                             f"going on to the next")
                self._record("rejoin_bail", mrad=round(off * 1e3, 1))

    def _after_send(self, sv, q: List[float]) -> None:
        self.speed_now = max(abs(a - b) for a, b in zip(sv.cmd, sv.prev_cmd, strict=True)) * sv.rate
        self.top_speed = max(self.top_speed, self.speed_now)
        self._cmd.update(zip(sv.names, sv.cmd, strict=True))
        if max(abs(a - b) for a, b in zip(sv.cmd, q, strict=True)) > 1e-6:  # not on its sample: how far off the plan
            pts = np.array(self._hist + [q], dtype=float)
            gap = float(np.min(np.max(np.abs(pts - np.asarray(sv.cmd)), axis=1)))
            self.plan_gap = max(self.plan_gap, gap)
            self.plan_gap_now = gap
        else:
            self.plan_gap_now = 0.0

    def _slack(self, slack_s: float) -> None:
        sv = self._servo
        if self.lead is not None and not self.lead.frozen and sv is not None:  # (reads in the slack; never raises)
            t0 = time.perf_counter()
            try:
                self._lead_tick(sv)
            except Exception as e:  # noqa: BLE001 -- the estimate is never worth a tick
                self.say_log(f"[lead] tick skipped: {type(e).__name__}: {e}")
            slack_s -= time.perf_counter() - t0
        if self.contact is not None and sv is not None:  # logging only: reads in the slack, never raises
            t0 = time.perf_counter()
            self.contact.tick(sv.cmd, sv.held is not None, slack_s)
            slack_s -= time.perf_counter() - t0  # what is left of it for the next logger
        if self.status is not None:  # the console's live status: at most 4 Hz, only with slack left; never raises
            t0 = time.perf_counter()
            self.status.tick(self, slack_s)
            slack_s -= time.perf_counter() - t0
        if self.on_slack is not None:
            self.on_slack(slack_s)

    def _lead_tick(self, sv) -> None:
        """One clean-or-not sample for the lead estimate: this tick's command step, the one before, the joints
        measured now. Not clean: a hold / pause, the RESUME ease-in, a clipped tick, a contact-watch flag."""
        names = list(sv.names)
        cmd = list(sv.cmd)
        flag = int((getattr(self.contact, "cur", None) or {}).get("would_stop_ticks", 0)) if self.contact is not None else 0
        prev = self._lead_prev
        if prev is None or prev[0] != names:
            self._lead_prev = (names, cmd, None, sv.clipped, flag)
            return
        _, prev_cmd, prev_step, clipped0, flag0 = prev
        step = [b - a for a, b in zip(prev_cmd, cmd, strict=True)]
        clean = lead_adapt.clean_tick(sv.held is not None, sv.resume_t is not None, sv.clipped != clipped0, flag != flag0)
        js = self.g2.joints(self.robot)
        meas = [js[n]["position"] for n in names]
        self.lead.observe(names, prev_cmd, cmd, prev_step, meas, 1.0 / sv.rate, clean)
        self._lead_prev = (names, cmd, step if clean else None, sv.clipped, flag)

    def _segment_start(self, sv) -> None:
        """A new servo stream: the RT guard on (servo_rt), the contact watch starts a move."""
        if not self.rt.depth:
            self._seg_rt = self.rt.enter()
        self._seg_t0 = self.now()
        if self.contact is not None:
            try:
                self.contact.start(sv.names, self.m, np.array(self._d.qpos), what=self._seg_what(sv.names))
            except Exception as e:  # noqa: BLE001 -- logging only
                self.contact.cur = None
                self.say_log(f"[contact] not watching this move: {type(e).__name__}: {e}")

    def rt_idle(self) -> None:
        """Nothing streams now (a segment ended, or a tool is over with its stream left open): the GC and
        the GIL switch interval as they were (servo_rt.SegmentGuard). The next servo tick takes it again."""
        while self.rt.depth:
            self.rt.exit()

    def _seg_what(self, names) -> str:
        arms = sorted(a for a, spec in self.profile.arms.items() if set(spec.joints) & set(names))
        return "+".join(arms) or "joints"

    def _segment_end(self, sv) -> None:
        """The stream ended: the guard off again, one line of its command gaps (and the contact watch's)."""
        self.rt_idle()
        try:
            c = self.contact.end() if self.contact is not None else None
            g = servo_rt.gap_summary(getattr(sv, "sent_t", []), sv.late)
            if g["ticks"] < 2:
                return
            g.update(t=round(getattr(self, "_seg_t0", 0.0), 2), what=self._seg_what(sv.names),
                     rt={k: v for k, v in (getattr(self, "_seg_rt", None) or {}).items()
                         if k in ("policy", "thread", "nice", "fifo", "gc_frozen")})
            if c is not None:
                g["contact"] = {k: c[k] for k in ("track_max_mrad", "track_joint", "torque_max_nm", "torque_joint",
                                                  "would_stop_ticks")}
            self.moves.append(g)
            del self.moves[:-200]
            line = (f"[servo] move {g['what']} {g['ticks']} ticks: gap p50 {g['gap_p50_ms']:.1f} p99 "
                    f"{g['gap_p99_ms']:.1f} max {g['gap_max_ms']:.1f} ms, {g['gaps_over_11ms']} over 11 ms, "
                    f"{g['gaps_over_15ms']} over 15 ms (watchdog)")
            if c is not None:
                line += f"; contact (log only) track max {c['track_max_mrad']:.1f} mrad"
                if c["torque_max_nm"] is not None:
                    line += f", torque residual max {c['torque_max_nm']:.1f} N*m"
                if c["would_stop_ticks"]:
                    line += f", WOULD HAVE STOPPED ({c['would_stop_ticks']} ticks)"
            self.say_log(line)
        except Exception as e:  # noqa: BLE001 -- the numbers are a log, never a reason to fail
            self.say_log(f"[servo] move summary failed: {type(e).__name__}: {e}")

    def _stopped_by(self, e: BaseException) -> None:
        """S8: one line (and a log entry) saying why the arm stopped and who closed the gate."""
        who = None
        try:
            who = self.gate.closed_by()
        except Exception as swx:  # noqa: BLE001 -- an older gate module / unreadable: the reason still goes out
            swallowed("real: read who closed the gate", swx)
        self._record("arm_stopped", why=f"{type(e).__name__}: {e}", by=who)
        self.say_log(f"[real] arm STOPPED ({type(e).__name__}): {e}" + (f" -- gate closed by {who}" if who else ""))
        guard = getattr(self, "guard", None)
        if guard is not None:  # an abort (STOP, a lost dead-man, frozen joints, a trip): the payload back to 0 kg
            guard.payload_zero(f"stopped: {type(e).__name__}")

    def _let_go(self) -> None:
        """A stop: the stream ends and another process (RESET's home.py) may move the arm now."""
        self.end_servo()
        self.gate.release_motion()
        self.publish_status()

    def publish_status(self) -> None:
        """The console's live status now (arm_status), from outside a servo tick: a tool's end, a new look, a stop.
        Non-blocking (a thread writes it), never raises."""
        if self.status is not None:
            self.status.publish(self, moving=False)

    def tag_stream(self, starts: List[Tuple[int, str]], ticks: int) -> None:
        """Status only (timing.stream, before it streams): the speed class of each stretch of the stream about to go
        out, as [(first tick, class)], so the console can say which class runs now. Changes no motion or check."""
        self._class_tag = (self.checked, list(starts), int(ticks))

    def release(self) -> None:
        """Done moving (end of the run): the stream ends and the one-mover lock is given up."""
        self._let_go()

    # --- the rehearsed path ---------------------------------------------------------
    def set_tube(self, traj: Optional[Dict[str, Any]], rad: float = TUBE_RAD) -> None:
        """Commands must stay within `rad` (worst joint) of some pose of this trajectory (trajrec's
        format: names / q / const). None takes the tube away."""
        if traj is None:
            self.tube = None
            return
        if not 0.0 < float(rad) <= TUBE_RAD_MAX:  # tighten-only (RT-13): never wider than the code's maximum
            self.say_log(f"[real] tube {rad} rad refused (0 < rad <= {TUBE_RAD_MAX}); using {TUBE_RAD_MAX}")
            rad = TUBE_RAD_MAX
        names = list(traj.get("names") or []) + list((traj.get("const") or {}).keys())
        rows = [list(r) + list((traj.get("const") or {}).values()) for r in (traj.get("q") or [])]
        if not rows:  # nothing moved in the rehearsal: the const pose is the path
            rows = [list((traj.get("const") or {}).values())]
        Q = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)
        self.tube = {"col": {n: k for k, n in enumerate(names)}, "Q": Q, "rad": float(rad)}

    def tube_off(self, target: Dict[str, float]) -> Optional[float]:
        """How far (rad, worst joint) `target` is from the nearest rehearsed pose; None without a tube.
        Read-only: a plan checks its poses before it moves (the lift probe's put-back); every command is
        still checked by _check_tube as it goes out."""
        t = self.tube
        if t is None:
            return None
        cols = [(t["col"][n], v) for n, v in target.items() if n in t["col"]]
        if not cols:
            return 0.0
        d = np.nanmax(np.abs(t["Q"][:, [k for k, _ in cols]] - np.array([v for _, v in cols])), axis=1)
        return float(np.nanmin(d))

    def _check_tube(self, target: Dict[str, float]) -> None:
        t = self.tube
        # a joint the rehearsal didn't record (names + const: every joint the twin had) is no part of the rehearsed
        # path: its command was never checked against it -- refused, not let through unchecked
        if missing := sorted(n for n in target if n not in t["col"]):
            self._refuse("commanded joints the rehearsal didn't record: " + ", ".join(missing))
        cols = [(t["col"][n], v) for n, v in target.items()]
        if not cols:
            return
        idx = [k for k, _ in cols]
        d = np.nanmax(np.abs(t["Q"][:, idx] - np.array([v for _, v in cols])), axis=1)
        k = int(np.nanargmin(d))
        self.tube_now = float(d[k])
        self.tube_max = max(self.tube_max, self.tube_now)
        if d[k] > t["rad"]:
            far = max(cols, key=lambda c: abs(t["Q"][k, c[0]] - c[1]))
            name = next(n for n, c in t["col"].items() if c == far[0])
            self._refuse(f"left the rehearsed path: {d[k] * 1e3:.0f} mrad from the nearest rehearsed pose "
                         f"({name}; tube {t['rad'] * 1e3:.0f} mrad)")

    def end_servo(self) -> None:
        if self._servo is not None:
            self._segment_end(self._servo)
            self.late += self._servo.late
            self.stops += self._servo.stops
            self.clipped += self._servo.clipped
            self._servo.late, self._servo.stops, self._servo.clipped = [], [], 0  # counted once
        self._servo = None  # joints hold their last target
        self._req, self._hist, self._off_plan = {}, [], False
        self._lead_prev = None
        if self.lead is not None:  # what was learned, kept for the next session (between streams, not in a tick)
            try:
                self.lead.save()
            except OSError as e:
                self.say_log(f"[lead] not saved: {e}")

    rally_top: Optional[float] = None  # use_rally_top's cap while it is in force (None: the session's own top)

    def use_rally_top(self, cap: Optional[float]) -> None:
        """Ping pong only (user 12-17, roplay.rally.robot_play; scripts/play_rally_robot.py asks it per process): this
        robot's operator-only top joint speed becomes `cap` rad/s instead of the transit class (speed_policy.session_top)
        -- the joint rule, the Servo's session ceiling and the step check all follow it (an in-memory profile copy with
        control.max_joint_vel_clear_rad_s = cap; the class speeds stay as they are). None goes back. Refused
        (ValueError) outside the operator-only session, with a governor or the vendor's limits on, or above
        speed_policy.rally_top (speed_caps.rally_top_rad_s under the stop-test evidence and HARD_CEILING_RAD_S). Loud."""
        from roplay.embodiment.profile import ControlSpec

        base = getattr(self, "_profile_before_rally", None) or self.profile
        if cap is None:
            if base is not self.profile:
                self.end_servo()
                self.profile, self.rally_top = base, None
                self.say_log(f"[real] ping pong top OFF: the session's top again ({speed_policy.session_top(base):g} rad/s)")
            return
        if not self.operator_only:
            raise ValueError("ping pong's top speed is for the operator-only session only (ROPLAY_OPERATOR_ONLY=1)")
        if self.speed_cap is not None or self.vendor_caps is not None:
            raise ValueError("ping pong's top speed: not with a two-cap governor or the vendor's limits on")
        top = min(speed_policy.rally_top(base), HARD_CEILING_RAD_S)
        cap = float(cap)
        if not speed_policy.session_top(base) - 1e-9 <= cap <= top + 1e-9:
            raise ValueError(f"ping pong top {cap:g} rad/s outside [{speed_policy.session_top(base):g}, {top:g}] "
                             f"(speed_caps.rally_top_rad_s under the stop-test evidence and the hard ceiling)")
        ctl = ControlSpec.model_validate({**base.control.model_dump(), "max_joint_vel_clear_rad_s": cap})
        self.end_servo()
        self._profile_before_rally = base
        self.profile, self.rally_top = base.model_copy(update={"control": ctl}), cap
        self.say_log(f"[real] PING PONG TOP {cap:g} rad/s (operator-only; the session's own top "
                     f"{speed_policy.session_top(base):g}; link points <= {base.speed_caps.operator_link_speed_m_s:g} m/s)")

    def use_vendor_limits(self, caps: Optional[Dict[str, float]]) -> None:
        """Opt-in (module doc; roplay.runtime.g2.gesture_player after its interlock): stream under the vendor's own
        per-joint limits `caps` ({joint: rad/s}), None to go back to the session's caps. Refused (ValueError) outside
        the operator-only session, or for a cap above the profile's vendor limit for that joint. The stream in progress
        ends (the next tick starts a fresh Servo, which takes the vendor ceiling only if the vendor's contact detection
        reads back on). Loud."""
        from roplay.embodiment.profile import vendor_joint_limits

        if caps is None:
            if self.vendor_caps is not None:
                self.end_servo()
                self.vendor_caps = None
                self.say_log("[real] vendor limits OFF: the session's caps again")
            return
        if not self.operator_only:
            raise ValueError("the vendor's limits are for the operator-only session only")
        rated = vendor_joint_limits(self.profile)
        bad = [n for n, c in caps.items() if n not in rated or not 0.0 < float(c) <= rated[n].vel_rad_s + 1e-9]
        if bad:
            raise ValueError(f"vendor caps outside the profile's vendor limits: {', '.join(bad)}")
        self.end_servo()
        self.vendor_caps = {n: float(c) for n, c in caps.items()}
        self.say_log(f"[real] VENDOR LIMITS ON for {len(caps)} joints (top {max(caps.values()):g} rad/s; no link-point "
                     f"limit, no {HARD_CEILING_RAD_S:g} rad/s ceiling): the vendor's contact detection is the guard")

    def _refuse(self, why: str) -> None:
        self.violations.append(why)
        self._record("safety_violation", why=why)
        self.say_log(f"[real] REFUSED (safety check): {why}")  # S8: why the arm stopped
        self.end_servo()
        raise SafetyViolation(why)

    def recover_blocker(self, exc: BaseException) -> Optional[str]:
        """Why the arm must NOT move on its own after `exc` (None: a software error, it may retreat
        up and go home). The robot refused (HAL, a joint out of range), the operator or a check
        stopped it, another process moves it, or the robot isn't healthy: a person looks first."""
        if {c.__name__ for c in type(exc).__mro__} & set(NO_RECOVER):
            return f"{type(exc).__name__}: the robot or the operator refused; a person looks first"
        try:
            bad = self.health()
        except Exception as e:  # noqa: BLE001 -- can't even read it: don't move
            return f"health unreadable ({type(e).__name__})"
        if bad:
            return "robot not healthy: " + "; ".join(bad)
        return None

    def _receipt_stats(self, cap: float, late: Sequence[float], stops: Sequence[dict], clipped: int) -> Dict[str, Any]:
        """Format the counters shared by the final receipt and the live snapshot."""
        return {"commands_checked": self.checked, "violations": list(self.violations),
                "requested_top_speed_rad_s": round(self.req_top_speed, 3), "top_speed_rad_s": round(self.top_speed, 3),
                "speed_cap_rad_s": round(cap, 3), "clipped_ticks": clipped,
                "plan_gap_max_mrad": round(self.plan_gap * 1e3, 1), "rejoins": list(self.rejoins),
                "tube_max_mrad": round(self.tube_max * 1e3, 1), "ticks": len(late),
                "ticks_near_watchdog": sum(t > self.tick_risk for t in late),
                "tick_late_max_ms": round(late[-1] * 1e3, 2) if late else 0.0,
                "stops": [{k: round(float(v), 1) if isinstance(v, float) else v for k, v in s.items()} for s in stops]}

    def receipt(self) -> Dict[str, Any]:
        """The run's safety receipt: what was checked, what was refused, the requested and commanded
        top speeds against the 0.3 rad/s rule, ticks the Servo shortened, how far a command got from
        the planned path (after a RESUME), servo ticks late enough to risk the HAL watchdog, every
        stop, health before and after. ok = nothing refused, nothing asked or sent over the rule, no
        tick near the watchdog, healthy at the end."""
        self.end_servo()
        cap = self.cap_top  # the rule (0.3 rad/s; a two-cap governor: the highest cap a tick was allowed)
        late = sorted(self.late)
        health = self.health()
        r = {**self._receipt_stats(cap, late, self.stops, self.clipped),
             "link_speed_m_s": current_link_limit(self), "speed_mode": speed_policy.mode(self),
             "link_check_ms_mean": round(self.link_check_sum / max(1, self.link_check_n) * 1e3, 3),
             "link_check_ms_max": round(self.link_check_max * 1e3, 3),
             "tube_rad": None if self.tube is None else self.tube["rad"],
             "tick_late_p99_ms": round(late[int(0.99 * (len(late) - 1))] * 1e3, 2) if late else 0.0,
             "health_before": list(self.health_before), "health_after": health,
             **self._rt_receipt()}
        if self.lookahead:  # (only when switched on: a run without it has the same receipt as before)
            r["lookahead"] = {"mode": self.lookahead, "ticks": self.lead_ticks,
                              "lead_max_mrad": round(self.lead_max * 1e3, 1),
                              **({"lead": self.lead.summary()} if self.lead is not None else {})}
        g = self.guard
        r["contact_trip"] = g.trip or (g.trips[-1] if g.trips else None)  # (the vendor stopped a pick: pick_guard)
        r["pick_guard"] = {k: v for k, v in g.summary().items() if k != "trip"}
        r["ok"] = (not self.violations and self.req_top_speed <= cap * (1 + SPEED_TOL) + 1e-9
                   and self.top_speed <= cap + 1e-6 and not r["ticks_near_watchdog"] and not health and not g.trips)
        return r

    RECEIPT_KINDS = ("join", "reach_replay", "carry_how", "retreat_how", "safety_violation", "interrupted",
                     "in_hand_check", "arm_stopped", "scene_check", "rejoin_bail", "contact_trip", "trip_cleared",
                     "pick_refused", "payload_set", "payload_skip")

    def receipt_now(self) -> Dict[str, Any]:
        """The safety receipt so far, read only (no end_servo, no health read: safe between tools and
        from the session log's writer): what was checked and refused, top speeds against the rule,
        shortened and late ticks, gate holds, RESUME rejoins, and the log entries that explain a hand-
        off or a stop (join, reach_replay, carry_how, retreat_how, safety_violation, interrupted)."""
        sv = self._servo
        late = sorted(list(self.late) + list(getattr(sv, "late", []) or []))
        stops = list(self.stops) + list(getattr(sv, "stops", []) or [])
        clipped = self.clipped + int(getattr(sv, "clipped", 0) or 0)
        return {**self._receipt_stats(self.cap_top, late, stops, clipped),
                "entries": [{"t": round(e.t, 2), "kind": e.kind, **e.data} for e in list(self.log)
                            if e.kind in self.RECEIPT_KINDS][-200:],
                **self._rt_receipt()}

    def _rt_receipt(self) -> Dict[str, Any]:
        """Logging only (never part of `ok`): command gaps per move and over the run, how the stream got
        its priority (servo_rt.boot_info), and the contact watch's numbers."""
        out: Dict[str, Any] = {"servo_gaps": servo_rt.merge_gaps(list(self.moves)), "moves": list(self.moves)[-50:],
                               "servo_rt": {"policy": servo_rt.policy(), **servo_rt.boot_info()}}
        if self.contact is not None:
            out["contact"] = self.contact.summary()
        return out

    def move_joints(self, names: Sequence[str], positions: Sequence[float], vel: float) -> None:
        q0 = self.commanded_positions(names)
        dist = max(abs(b - a) for a, b in zip(q0, positions, strict=True))
        vel = min(vel, current_cap(self))
        # min-jerk peaks at MINJERK_PEAK x the mean speed and at 5.77 d / T^2 acceleration: long enough for both the
        # cap and the default speed class's acceleration under it (NEAR: near_accel_rad_s2; audit RT-37)
        acc = speed_policy.class_limits(self.profile, current_cap(self))[speed_policy.default_class(self.profile)][1]
        dur = max(MOVE_MIN_S, MINJERK_PEAK * dist / vel, math.sqrt(5.7735 * dist / acc) if acc > 0 else 0.0)
        rate = self.profile.control.joint_servo_rate_hz
        n = max(1, math.ceil(dur * rate))
        n = link_move_ticks(self, names, q0, positions, n,  # longer where a link point would pass NEAR's link speed
                            lambda s: s * s * s * (10 - 15 * s + 6 * s * s))
        for k in range(1, n + 1 + round(MOVE_HOLD_S * rate)):
            s = min(1.0, k / n)
            a = s * s * s * (10 - 15 * s + 6 * s * s)
            self.servo(names, [x + (y - x) * a for x, y in zip(q0, positions, strict=True)])
        self.end_servo()

    # --- grippers ----------------------------------------------------------------------
    def command_end_effector(self, name: str, command: Sequence[float]) -> None:
        spec = self.profile.end_effectors.get(name)
        if not isinstance(spec, ParallelGripperSpec) or len(command) != 1:
            raise SafetyViolation(f"{name}: unknown end effector or bad command {command}")
        lo, hi = sorted((spec.open_command, spec.closed_command))
        c = float(command[0])
        if math.isnan(c) or not lo - 1e-9 <= c <= hi + 1e-9:
            raise SafetyViolation(f"{name}: command {c} outside [{lo}, {hi}]")
        self.guard.before_command()  # (a latched vendor trip: the hand never opens or closes after it)
        self._need_motion()
        try:
            self._hold_while_paused()  # PAUSE: wait (the arm's stream, if any, held alive) for RESUME
            self.gate.check()  # a one-shot vendor command: the gate can only refuse to send it
            self.gate.require_deadman()
        except self.gate.MotionStopped as e:
            self._stopped_by(e)
            self._let_go()
            raise
        self._trip_tick()  # (inside a pick span: not sent after a trip)
        self.guard.on_gripper(name, c)  # (an opening command: the payload back to 0 kg first)
        self.gate.active(self.who, force=True, until=time.time() + GRIPPER_MOVE_S)  # the fingers move
        self.robot.move_end_effector_joint([c], [0.0], name)  # GDK groups are named like the profile's
        self._record("end_effector", name=name, command=[c])
        self._synced = -1.0  # the fingers are moving: read them again before anyone plans

    def end_effector_state(self, name: str) -> EndEffectorState:
        side = name.split("_")[0]
        st = self.robot.get_end_state()[f"{side}_end_state"]
        spec = self.profile.end_effectors.get(name)
        names = list(st.get("names") or []) if hasattr(st, "get") else []
        if names and spec is not None and getattr(spec, "joint", None) and names[0] != spec.joint \
                and name not in self._ee_name_warned:
            # (audit RT-43) the GDK's first end state isn't this tool's joint. Logged loudly, once per tool, not
            # refused: the real GDK's end-state names are unverified (robot day: check, then make it a refusal)
            self._ee_name_warned.add(name)
            self.say_log(f"[real] WARNING {name}: the GDK's {side}_end_state[0] is {names[0]}, not the profile's "
                         f"{spec.joint} -- the gripper reading may be the wrong joint")
        e = st["end_states"][0]
        if e.get("err_code"):
            raise SafetyViolation(f"{name}: gripper error {e['err_code']}")
        return EndEffectorState([float(e["position"])], [float(e["effort"])])

    # --- base: only with a g2base.Base (runtime.navigation.real_base); demo 1 doesn't drive ------
    moves_arms_while_driving = False  # arms and wheels take turns

    def _driver(self, move: bool = True):
        if move:
            self._need_motion()
        if self.drive is None:
            self._refuse("RealG2 doesn't drive here (no base given: demo 1 is stationary)")
        return self.drive

    def base_pose(self) -> Tuple[float, float, float]:
        return (0.0, 0.0, 0.0) if self.drive is None else self.drive.pose()

    def move_base_to(self, x: float, y: float, yaw: float, radius: Optional[float] = None) -> None:
        self._driver().move_base_to(x, y, yaw, radius)

    def shift_base(self, dx: float, dy: float, dyaw: float) -> None:
        self._driver().shift_base(dx, dy, dyaw)

    def creep(self, dist: float, arms: Optional[Dict[str, float]] = None, arms_from: float = 0.0) -> None:
        self._driver().creep(dist, arms, arms_from)

    def dock_at(self, station: str):
        return self._driver().dock_at(station)

    def planning_state(self, pose: Tuple[float, float, float]):
        return self._driver(move=False).planning_state(pose)

    def bumps(self) -> List[str]:
        return [] if self.drive is None else self.drive.bumps()

    def go_to_station(self, name: str, keep=None):
        """Leave, drive, arrive and dock: the same trip as the twin (runtime.navigation.trip)."""
        from roplay.runtime.navigation.trip import go_to_station

        self._driver()
        return go_to_station(self, name, keep=keep)

    # --- sensors: A2 -----------------------------------------------------------------------
    def camera_frame(self, name: str) -> CameraFrame:
        raise NotImplementedError("camera frames on RealG2 come with A2 (eyes)")

    def lidar_scan(self, name: str) -> LidarScan:
        raise NotImplementedError("LiDAR on RealG2 comes with demo 2")

    # --- character: the voice session owns the speaker -------------------------------------
    def say(self, text: str) -> None:
        self._record("say", text=text)
        self.say_log(f"[say] {text}")

    def set_led(self, rgb: Tuple[int, int, int], mode: str = "hold") -> None:
        self._record("led", rgb=list(rgb), mode=mode)

    def _upright_torso(self) -> Dict[str, float]:
        """Twin compatibility (carry before driving): with the torso off, it stays as it is."""
        return dict(zip(self.torso_joints, self._read(self.torso_joints), strict=True))
