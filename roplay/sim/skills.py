"""The tools' backend in the twin: go_to / look / pick (place, discard, hand_over next) on a
SimRobot, each returning a receipt.

Perception here is the twin's truth (`look` reads item poses from the scene) behind the same
PerceivedObject contract the camera pipeline fills in Phase 4. Everything else is the real
stack: navigation + LiDAR docking, the skill library, the grab planner, the staged grab.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.robot.interface import Interrupted, PathBlocked
from roplay.skills import load_library
from roplay.skills.adapt import retrieve
from roplay.storage.schemas import PerceivedObject, Receipt

SHAPES = {"cylinder": "cylinder", "box": "box", "tray": "box", "superquadric": "superquadric"}
CARRY_XY = (0.36, 0.20)  # m, base_link: where the carrying hand waits while driving (inside the 0.40 m footprint)
REPLAY_START_TOL = 0.03  # rad: a rehearsed retreat is replayed only from within this of its start
REPLAY_HOLD_MAX_S = 2.0  # s: a pause inside a replayed segment is held at most this long
LIFT_SHARE = 0.5  # a lifted item rises with the hand: under this share of the hand's rise, it stayed behind
LIFT_MIN_M = 0.02  # m the hand must have risen before that is judged (the first mm are the pads taking the weight)
LOST_FRACTION = 0.6  # real robot: a finger reading under this share of the held item's width = it fell out
# at the top of the lift: the reading closed more than this share of the way from where the fingers settled on the
# item to the close's last command = the hand is empty (_came_up_check). A held item keeps the fingers where they
# settled (the twin 12-12: within ~0.3 mm through the lift); an empty hand closes onto the command (12-05 side25:
# 81.4 -> 67.9 mm). DESIGN VALUE 2026-12-12: half way. Robot: the lift readings of held items (grasp_steps + lift_empty)
LIFT_EMPTY_SHARE = 0.5
CARRY_MIN_Z = 1.05  # m (map z) for the TCP: a carried item's bottom clears cups standing on the 0.76-0.80 m tables
# other spots the carrying hand may wait at (base_link x, y on the holding arm's side, extra height),
# tried in order, each with the wrist turned about the vertical by CARRY_TURNS (rad, + = inward)
CARRY_SPOTS = ((CARRY_XY[0], CARRY_XY[1], 0.0), (0.30, 0.20, 0.0), (0.34, 0.12, 0.0), (0.28, 0.14, 0.05),
               (0.36, 0.20, 0.08))
CARRY_TURNS = (0.0, 0.4, 0.8, -0.4, 1.2, -0.8, 1.6)
# Straightening a leaned torso before a drive with the arms riding along (SimSkills._straighten_riding):
RIDE_LEAN_MIN = 0.02  # rad: a torso this close to upright isn't leaned
RIDE_SLACK = 0.002  # m an arm part may pass closer than it starts (or than ARM_GAP), the checks' own step size
RIDE_STEPS = 8  # poses checked along the straightening
RETREAT_FRACS = (0.5, 0.35, 0.2)  # of the way from the hand toward its shoulder (base x / y), for a retreat
CARRY_TILT = 0.5  # rad the held item may tip on a planned (not straight-line) carry path (0.3: seed 1 found no path)
# m the hand may sink below the carry height on a planned (joint-space) carry path, which starts there after a
# straight rise: the plan's clearance is the arm's alone, so a held item swung lower can be dragged over the table
# it came from (12-06: an IK restart's fresh arm shape planned the burger box back down onto its table)
CARRY_DIP = 0.01
CARRY_SPEED = 0.12  # m/s for the carry move (the speed cap still applies per joint)
# m: the commanded hand must be this close to the grasp point (the measured one: grab's gate). One rule with the
# planner's line (cartesian.PATH_TOL) and the real pre-close gate (grab.MEAS_GRASP_TOL): motion/shared (B3 handed on)
from roplay.motion.shared import GRASP_TOL_M as GRASP_TOL  # noqa: E402
# Letting go (place / drop / a lost item): the fingers open the held width plus this, no wider than RELEASE_OPEN_MAX_M
# (the profile's max_width_m 0.120; the command clips at 0.1178 anyway: motion/shared.max_opening). 1.5 cm a side:
# the A2 twin's value, kept (was four literals here).
RELEASE_OPEN_MARGIN_M = 0.03
RELEASE_OPEN_MAX_M = 0.12
# The fixed waits of a drop (cycle-time cut P5, 12-21; docs/research/cycle_time_1221.md "Cuts, 12-21"). Default: as
# before (0.6 s for the fingers to open, 0.5 s after the retreat). $ROPLAY_FAST_WAITS=1 (default off): the release wait
# is the measured finger open time -- the slowest settle of the robot's opens on 12-02 (thor_logs/calib
# bench_20261202_*_open_x.json: +27 mm in 0.24-0.28 s, +35 mm in 0.37 s; a release opens the held width + 30 mm),
# rounded up to 0.4 s -- and the wait after the retreat 0.2 s (no measured basis for 0.5; arm lag 78 ms).
FAST_WAITS_ENV = "ROPLAY_FAST_WAITS"
RELEASE_WAIT_S, RELEASE_WAIT_FAST_S = 0.6, 0.4
AFTER_RETREAT_S, AFTER_RETREAT_FAST_S = 0.5, 0.2


def fast_waits_on() -> bool:
    return os.environ.get(FAST_WAITS_ENV, "0").strip().lower() in ("1", "on", "true", "yes")


def drop_waits() -> Tuple[float, float]:
    """(release wait, after-retreat wait) in s: $ROPLAY_FAST_WAITS's, else as before."""
    return (RELEASE_WAIT_FAST_S, AFTER_RETREAT_FAST_S) if fast_waits_on() else (RELEASE_WAIT_S, AFTER_RETREAT_S)
# an item (no skill for its kind) wider than the gripper's real widest opening (motion/shared.max_opening: the command's
# 0.1178 m, not the profile's 0.120) less this is refused as too wide: 5 mm a side for the fingers to close round it
WIDE_MARGIN_M = 0.01
RETREAT_UP = 0.10  # m the hand rises after letting go (at least)
FINGER_BELOW_TCP = 0.016  # m: the OmniPicker's fingertips reach this far below its TCP (pad centre)
BIN_ITEM_GAP = 0.02  # m: a drop spot keeps this (plus the held item's half size) from what's already in the bin
SQUARE_TOL = 0.02  # rad: re-square the base to the table before leaving if it's turned more than this


class LiftSlip(Interrupted):
    """The item stayed down while the hand lifted (a lift the pick left to the transport): the motion stops at the
    top of the lift, the drop reports the miss as the pick's own lift does."""


@dataclass
class Held:
    item: str
    arm: str
    bottom_in_tcp: np.ndarray  # the object's bottom centre in the gripper's own (TCP) frame, as gripped:
    #                            it doesn't change while the robot drives or turns
    width: float  # across the item where the fingers hold it
    extents: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # the item's full x / y / z size
    picked_from: Optional[np.ndarray] = None  # world point its bottom stood on: "put it back" goes there first


HELD_TURNS = (0.0, -0.4, 0.4, -0.8, 0.8)  # rad about the vertical, tried for a held item's release
BIN_TIP = 0.5  # rad the hand may also tip (about a level axis) when dropping into a bin
BIN_TIP_FAR = 1.0  # rad: and further, when even that is out of reach (an item held from the top: the
# hand points down, the wrist sits a gripper length above the item; tipped, the wrist comes back
# toward the shoulder. A short box gripped top-down missed a bin 95 cm out by 6-42 mm at 0.5 rad)
BIN_REACH = 1.0  # m from base_link: a bin this close is dropped into from where the robot stands


def bin_absent_line(item: str) -> str:
    """What the robot says when the scene's bin is a placeholder (the eyes saw no bin: BinMeas.fit.absent, EYE-39):
    the drop isn't tried and the arm stays in service. Spoken as is (VO / B5's refusals: a reason + what helps)."""
    return (f"I can't see the bin, so I won't drop {item} anywhere. Could you put the bin where I can see it, "
            f"by the table, and ask me again?")


def _receipt_on_error(fn):
    """A skill never crashes the caller: a planner or solver exception (an IK QP that won't solve, a
    drive refused mid-skill) comes back as a failed receipt with what happened and what's in the
    hand; the arm holds where it is. A safety stop (SafetyViolation) and a reflex hold (Interrupted)
    still propagate: they mean "stop", not "this didn't work"."""
    import functools

    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        from roplay.robot.safety import SafetyViolation

        try:
            return fn(self, *args, **kwargs)
        except (SafetyViolation, Interrupted):
            raise
        except Exception as e:  # noqa: BLE001 -- turned into the skill's own failure receipt
            try:
                self.r.end_servo()
            except Exception:  # noqa: BLE001
                pass
            self.activity = ""
            hand = f"still holding {self.held.item}" if self.held else "hand empty"
            stage = "drive" if isinstance(e, PathBlocked) else "error"
            what = f"Couldn't step closer: something in the way ({e})" if isinstance(e, PathBlocked) else \
                f"Couldn't finish ({type(e).__name__}: {e})"
            return self._rc(fn.__name__, "failed", f"{what}; {hand}, holding still.",
                            self.r.now(), stage=stage,
                            data={"error": f"{type(e).__name__}: {e}"[:300], "holding": self.held.item if self.held else None})
    return run


def _ease(a: float) -> float:
    return a * a * (3 - 2 * a)


def _corner_dip(R: np.ndarray, extents) -> float:
    """How far (m) the low edge of an upright held item's bottom drops below its centre when the hand
    tips by R (world; a bound: the bottom's half diagonal times the sine of the tip)."""
    tip = math.acos(max(-1.0, min(1.0, float(R[2, 2]))))
    return 0.5 * float(np.hypot(extents[0], extents[1])) * math.sin(min(tip, math.pi / 2))


BIN_LOW_ABOVE_FLOOR_M = 0.010  # m: a low drop spot = the item's bottom this far above the bin's floor (+ the skill's low_z)
BIN_LOW_FINGER_M = 0.03  # m: an open finger's own thickness outside the opening (link4 + pad; twin geometry, rounded up)
BIN_LOW_SLACK_M = 0.01  # m: on top of the gate's gap, for the arm's tracking down there (design value 2026-12-12)
BIN_DEEP_SPOTS = 6  # low / mid spots offered per level once something's in the bin (the planner checks a few of them)


def bin_low_on() -> bool:
    """Drops low in the bin first (discard's deep spots): on unless env ROPLAY_BIN_LOW is 0 / off (then at the
    opening only, as before 12-12)."""
    import os

    return os.environ.get("ROPLAY_BIN_LOW", "1").strip().lower() not in ("0", "off", "false", "no")


def stop_view(robot):
    """What the base's obstacle stop (runtime.navigation.watch) sees from where the robot stands, for the stance planner
    (GrabPlanner.stop_obstacles): a callable giving the watch's own obstacles (ObstacleWatch.obstacles of the robot's
    latest LiDAR sweeps, base frame), read once per robot time and pose. None: no stop to respect here (a backend
    without LiDAR sweeps -- RealG2 today -- or the stop switched off)."""
    if not getattr(robot, "obstacle_stop", False) or not getattr(robot.profile, "lidars", None) \
            or not hasattr(robot, "lidar_scan"):
        return None
    from roplay.runtime.navigation.watch import ObstacleWatch

    watch = ObstacleWatch(robot.profile, robot.base_z)
    memo: Dict[str, object] = {}

    def obstacles():
        key = (robot.now(), tuple(round(float(v), 5) for v in robot.base_pose()))
        if memo.get("key") != key:
            memo["key"], memo["obs"] = key, watch.obstacles([robot.lidar_scan(n) for n in robot.profile.lidars])
        return memo["obs"]

    return obstacles


class SimSkills:
    def __init__(self, robot, library=None, stationary: bool = False, allow_torso: bool = True, arms=None):
        """stationary: the base never moves (demo 1); allow_torso False: the torso stays put;
        arms: the arms it may use (default all)."""
        from roplay.motion.stance import GrabPlanner

        self.r = robot
        self.P = robot.profile
        self.lib = library or load_library()
        self.gp = GrabPlanner(self.P, robot.m, allow_base=not stationary, allow_torso=allow_torso, arms=arms)
        self.gp.stop_obstacles = stop_view(robot)  # (the base's obstacle stop as a base move from here will meet it)
        self.at: Optional[str] = None
        self.held: Optional[Held] = None
        self.activity = ""  # "pick:lift:burger_box_0" -- what the robot is doing right now
        from roplay.motion.grip_log import GripLog, robot_log_path

        # every grip tried and how it went; on the real robot to its grip log (what learn.real_grips ranks grips by).
        # 12-15: pick_place --real (the grip trials, every real pick since 12-05) kept them in memory only, so the
        # log held 2 rows and the grip choice never learned that a top pinch on the can's rim slips
        real = not getattr(robot, "sees_truth", True)
        self.grip_log = GripLog(robot_log_path(), source="robot") if real else GripLog()
        self.missed: Dict[str, set] = {}  # item -> grip families that missed it (not tried on it again)
        self.only_grip: Optional[str] = None  # set: the next pick uses exactly this grip (a rehearsed one)
        self.only_drop: Optional[str] = None  # set: the next bin drop uses exactly this spot option (a rehearsed one)
        self.put_back_only = False  # set (grip trials, rehearse.pick_then): a table place goes only where it was picked
        # set: the next retreat replays these joint waypoints (the rehearsal's own retreat), if it starts there
        self.replay_retreat: Optional[List[Dict[str, float]]] = None
        # set: the next pick's reach / the next drop's carry replay these (the rehearsal's own), if they start
        # there. Planned again from the real robot's state, the left arm's reach took another arm shape (robot
        # day 12-05: the shoulder went the other way and left the rehearsed tube a second in)
        self.replay_reach: Optional[List[Dict[str, float]]] = None
        self.replay_carry: Optional[List[Dict[str, float]]] = None
        self.replay_lower: Optional[List[Dict[str, float]]] = None  # ... and the drop's lower, when it was its own motion
        # ... and the pick's lines in ("pre", "grasp"), when they were motions of their own (a reach streamed alone)
        self.replay_lines: Optional[Dict[str, Optional[List[Dict[str, float]]]]] = None
        self.rest: Optional[Dict[str, float]] = None  # arm joints an empty hand goes back to (a table's start pose)
        # set (more items of a request to come): after a drop the empty hand waits at a ready pose by the table
        # (roplay.motion.ready, solved from the arm after the drop) instead of going back to `rest`, when one passes
        self.wait_ready = False
        self.rest_used: Optional[Dict[str, float]] = None  # where the last retreat took the hand (rest or ready)
        # set (rehearse.run_pick_place: a drop follows the pick): the pick stops with the fingers closed on the
        # item and the drop lifts it, in one motion with the carry and the lower (no stop at the top of the lift)
        self.lift_into_transport = False
        self._lift_pending: Optional[Tuple[str, str, np.ndarray, np.ndarray]] = None  # (arm, item, lift point, quat)
        self._lift_grip: Optional[Tuple[PerceivedObject, dict]] = None  # the pick whose lift is pending (obj, its data)
        # the last close that held: (arm, item, settled reading, last command) -- the lift's empty-hand check
        self._grip_hold: Optional[Tuple[str, str, float, float]] = None
        self.bin_low = True  # discard tries spots just above the bin's floor first (rehearse(bin_low=False): not)
        self.last_drop: Optional[str] = None  # the drop the last _release_at planned (its option's name)
        # perception's position spread per item (1 sigma xy, m; the eyes' ItemMeas.pose_std[0]): the
        # pick keeps the open fingers 2 sigma from it each side or asks for a closer look. Whoever builds
        # the skills from a scene.yaml fills it; empty = positions as seen (the twin's truth)
        self.pose_std: Dict[str, Optional[float]] = {}

    @property
    def activity(self) -> str:
        """What the robot is doing right now ("pick:lift:burger_box_0"; "" between stages)."""
        return getattr(self, "_activity", "")

    @activity.setter
    def activity(self, what: str) -> None:
        # the real robot hears every change (RealG2.on_activity, 12-13: the phase a vendor trip is said at, and the
        # payload's start at a confirmed grasp's lift); the twin has no such hook and nothing changes there
        self._activity = what
        hook = getattr(self.r, "on_activity", None)
        if hook is not None:
            hook(what)

    def _avoid(self, obj: PerceivedObject) -> set:
        return set(self.missed.get(obj.object_id, ())) | self.grip_log.bad(obj.label)

    def _log_grip(self, obj: PerceivedObject, data: dict, result: str) -> None:
        from roplay.motion.grip_log import grip_key

        # the last grip, as the console shows the hand (status only: roplay.runtime.g2.arm_status.skills_extra)
        self.last_grip = {"item": obj.object_id, "grip": data.get("grip", ""), "result": result, "gap_m": data.get("gap_m"),
                          "item_width_m": data.get("item_width_m"), "in_hand_seen": data.get("in_hand_seen"),
                          "stall_warning": data.get("stall_warning"), "t": round(float(self.r.now()), 2)}
        steps = [e.data for e in self.r.log if e.kind == "grasp_steps"][-1:] if hasattr(self.r, "log") else []
        self.grip_log.add(item=obj.object_id, kind=obj.label, shape=obj.shape,
                          extents=[round(float(v), 4) for v in obj.extents], grip=data.get("grip", ""),
                          arm=data.get("arm"), skill=data.get("skill"), result=result,
                          gap_m=data.get("gap_m"), item_width_m=data.get("item_width_m"),
                          grasp_err_m=(data.get("tcp_err_m") or {}).get("grasp"),
                          in_hand_seen=data.get("in_hand_seen"), steps=steps[0].get("steps") if steps else None,
                          grasp_tcp_base=data.get("grasp_tcp_base"), grasp_rel_item=data.get("grasp_rel_item"),
                          approach_base=data.get("approach_base"), torso_moved=data.get("torso_moved"),
                          stall_warning=data.get("stall_warning"), probe=data.get("probe"),
                          **{k: data[k] for k in ("payload", "width_check", "replaces_held", "slipped_at")
                             if data.get(k) is not None})
        if result in ("missed", "slipped") and data.get("grip"):
            self.missed.setdefault(obj.object_id, set()).add(grip_key(data["grip"]))

    def _doing(self, what: str) -> None:
        self.activity = what
        self.r._record("activity", what=what)

    def _squeeze(self, item: str, arm: str, stall_m: Optional[float]):
        """How far past the stall the fingers keep closing on `item` (roplay.motion.squeeze: its mass band's heavy end,
        the grip's friction, its category's rigidity), or None (off: ROPLAY_GRIP_SQUEEZE=0, or the scene doesn't know
        the item)."""
        from roplay.motion import squeeze

        if not squeeze.enabled():
            return None
        it = next((i for i in getattr(self.r.scene, "items", []) if i.name == item), None)
        if it is None:
            return None
        return squeeze.for_item(it, self.P, self.P.arms[arm].end_effector, stall_m=stall_m)

    def _stopped(self, tool: str, e: Interrupted, t0: float, where: str, data: Optional[dict] = None) -> Receipt:
        """The reflex held the robot: report where it stopped and what's in the hand."""
        settle = self.r.settle_time()
        data = dict(data or {}, held_at=round(e.at, 3), settled_s=round(settle, 3), stopped_during=self.activity,
                    holding=self.held.item if self.held else None, at=self.at)
        hand = f"holding {self.held.item}" if self.held else "hand empty"
        self.activity = ""
        return self._rc(tool, "stopped", f"Stopped {where}: {hand}, holding still. ({e.reason})", t0,
                        stage=where.split()[-1], data=data)

    def _tcp_now(self, arm: str, measured: bool = False):
        """The arm's TCP (position, wxyz) in the world, from the commanded joints (where moves chain
        from), or `measured`: from the joints' readings (where the hand really is)."""
        ik = self.gp.iks[arm]
        ik.sync(self.r.d.qpos)
        read = self.r.joint_positions if measured else self.r.commanded_positions
        ik.set_joints(dict(zip(ik.joints, read(ik.joints), strict=True)))
        return ik.fk(frame="world")

    def _bottom_from_tcp(self) -> np.ndarray:
        """World vector TCP -> held item's bottom, for the hand as it is now."""
        import mink

        _, quat = self._tcp_now(self.held.arm)
        return mink.SO3(np.asarray(quat)).as_matrix() @ self.held.bottom_in_tcp

    def _hold_from_now(self, item: str, arm: str, extents, width: float, picked_from=None) -> None:
        """Mid-pick stop with the fingers closed on the item: it's held as it sits in the hand now."""
        bottom = self.r.d.body(item).xpos - np.array([0.0, 0.0, extents[2] / 2])
        self.held = Held(item, arm, self._bottom_in_hand(arm, bottom), width, tuple(extents), picked_from=picked_from)
        self.gp.iks[arm].held = (item,)

    def _bottom_in_hand(self, arm: str, bottom_world, hand=None) -> np.ndarray:
        """The held item's bottom centre in the TCP frame, with the fingers closed on it: the hand from
        the measured joints (not the plan, not the commands: a hand that sat 8 mm high on the item
        holds it 8 mm lower in the hand), the item where it was seen except across the fingers, where
        closing them centred it between the pads (the calibration's centre offset, 0 until measured).
        `hand`: the measured TCP (pos, wxyz) when the fingers closed, if the hand has moved since."""
        import mink

        from roplay.embodiment import make_end_effector
        from roplay.motion.fingers import centre_offset, finger_profile

        tcp, quat = hand if hand is not None else self._tcp_now(arm, measured=True)
        R = mink.SO3(np.asarray(quat)).as_matrix()
        b = R.T @ (np.asarray(bottom_world, float) - np.asarray(tcp, float))
        w = make_end_effector(self.r, self.P.arms[arm].end_effector).width()
        b[1] = finger_profile(self.gp.m, self.P, arm).centre_y(w) + centre_offset(self.P, w)
        return b

    def now(self) -> float:
        return self.r.now()

    def wait(self, dt: float) -> None:
        """Let time pass, everything held (waiting for the customer)."""
        if dt > 0:
            self.r.advance(dt)

    def _rc(self, tool, status, say, t0, **kw) -> Receipt:
        return Receipt(tool=tool, status=status, say=say, t_start=t0, t_end=self.r.now(), **kw)

    # --- go_to / look ---------------------------------------------------------------
    def _carry(self, place: Optional[str] = None) -> float:
        """Get the held item ready to drive, without moving the base yet: straighten the torso
        with both hands kept still in the room, raise the holding hand straight up until the
        item clears anything on the table, then bring it in close (same rotation it gripped
        with) so hand + item stay inside the footprint. Returns the worst TCP error."""
        from roplay.motion.cartesian import move_tcp
        from roplay.motion.grab import lean_holding_hands

        r, h = self.r, self.held
        upright = r._upright_torso()
        if not self._straighten_riding(upright):
            t_l = r.now()
            lean_holding_hands(r, self.gp.iks, upright, sync_qpos=r.d.qpos)
            r._record("straightened", how="hands_still", move_s=round(r.now() - t_l, 2))
        ik = self.gp.iks[h.arm]
        ik.sync(r.d.qpos)
        ik.set_joints(dict(zip(ik.joints, r.commanded_positions(ik.joints), strict=True)))
        p_now = ik.fk(frame="world")[0]
        q = np.asarray(self._tcp_now(h.arm)[1])  # keep the hand's rotation as it is
        up = np.array([p_now[0], p_now[1], max(p_now[2], CARRY_MIN_Z)])
        goal = None
        if place in r.venue.stations:
            st = r.venue.stations[place]
            goal = (st.stand.x, st.stand.y)
        found = self._carry_path(ik, h.arm, p_now, q, up[2], (h.item,), goal_xy=goal)
        if found is not None:
            from roplay.motion.cartesian import servo_path

            path, dist, ang = found
            servo_path(r, ik, path, dist, ang, speed=CARRY_SPEED, classes="reach")  # (the item in hand, in the clear)
            return 0.0
        # no rehearsed way in: the old two straight lines, rotation held (reports how far off it ended)
        e1 = move_tcp(r, ik, up, q, frame="world", sync_qpos=r.d.qpos, ignore=(h.item,))  # (the lift-off: approach)
        x, y, yaw = r.base_pose()
        side = 1.0 if h.arm.startswith("l") else -1.0
        bx, by = CARRY_XY[0], side * CARRY_XY[1]
        c, s_ = math.cos(yaw), math.sin(yaw)
        target = np.array([x + c * bx - s_ * by, y + s_ * bx + c * by, up[2]])
        e2 = move_tcp(r, ik, target, q, frame="world", sync_qpos=r.d.qpos, ignore=(h.item,), classes="transit")
        return max(e1, e2)

    def _straighten_riding(self, upright: Dict[str, float]) -> bool:
        """Straighten a leaned torso with the arms riding along (their joints held: the hands come back and up with
        the chest, as a person straightens up holding something), when that sweep keeps every arm part clear: never
        closer to anything than it starts (less RIDE_SLACK) nor nearer than ARM_GAP where it starts further. True if
        it did (or there was no lean); False: nothing moved (the caller straightens with the hands kept still).

        Why not hands still first: a pick that needed a lean (a stance planned short of the base's obstacle stop,
        12-16) ends with the arm reaching far; straightening under a hand held still in the room stretches that arm
        to its joint limits (demo-2 soda: joint 3 at its limit, the elbow straight, the hand 0.70 m out), from where
        no carry path brings it in -- and a free hand the lean had brought down onto the table stays on it, so the
        trip finds no room to fold it."""
        from roplay.runtime.navigation.posture import joint_path_gap
        from roplay.runtime.navigation.trip import ARM_GAP

        r = self.r
        names = [j for j in upright if j in self.P.joints]
        now = dict(zip(names, r.commanded_positions(names), strict=True))
        if max((abs(upright[j] - now[j]) for j in names), default=0.0) <= RIDE_LEAN_MIN:
            return True
        if not hasattr(r, "planning_state"):
            return False
        import time as _time

        t_chk = _time.perf_counter()
        m, qpos = r.planning_state(r.base_pose())
        held = (self.held.item,) if self.held else ()
        g0 = joint_path_gap(m, qpos, now, now, steps=1, skip=held)[0]
        need = min(ARM_GAP, g0) - RIDE_SLACK
        for f in np.linspace(0.0, 1.0, RIDE_STEPS + 1)[1:]:
            q = {j: now[j] + f * (upright[j] - now[j]) for j in names}
            if joint_path_gap(m, qpos, q, q, steps=1, skip=held)[0] < need:
                r._record("straighten", how="hands_still", check_ms=round((_time.perf_counter() - t_chk) * 1e3, 1))
                return False
        check_ms = round((_time.perf_counter() - t_chk) * 1e3, 1)
        if hasattr(r, "end_servo"):
            r.end_servo()
        from roplay.motion.grab import LEAN_VEL
        from roplay.robot.speed_cap import current_cap

        t0 = r.now()
        r.move_joints(names, [upright[j] for j in names], min(LEAN_VEL, current_cap(r)))
        r._record("straighten", how="riding", from_gap=round(g0, 4), check_ms=check_ms, move_s=round(r.now() - t0, 2))
        return True

    def _carry_path(self, ik, arm: str, p_now: np.ndarray, q_now: np.ndarray, z_up: float, ignore=(),
                    spots=None, inside: bool = True, goal_xy=None):
        """A rehearsed way to bring the held item in for driving: one smooth move that rises first
        and then swings in (the item stays upright: the hand may only turn about the vertical, which
        a far pick often needs -- the grasp's rotation held fixed is out of reach near the body).
        Candidates: a few carry spots inside the footprint x wrist turns, nearest-to-as-is first; the
        first whose whole path solves and whose arm ends inside the base (as navigation measures
        it) wins. Returns (joint path, TCP distance, turn) or None. Nothing moves.
        `spots`: other (base x, y on the arm's side, extra height) to try instead of CARRY_SPOTS;
        `inside` False: the arm needn't end inside the footprint (not for driving)."""
        import mink

        from roplay.motion.cartesian import rehearse_poses
        from roplay.runtime.navigation.posture import arm_points_base, footprint_radius
        from roplay.runtime.navigation.trip import ITEM_HEADROOM, OVERHANG_OK, furniture_top

        r = self.r
        x, y, yaw = r.base_pose()
        c, s_ = math.cos(yaw), math.sin(yaw)
        side = 1.0 if arm.startswith("l") else -1.0
        start = ik.arm_q()
        R0 = mink.SO3(q_now)
        # (navigation's measure of the arm, on the planning copy: only needed when it must end inside the
        # footprint -- a robot that doesn't drive has no planning copy of its base)
        m, qpos = r.planning_state((x, y, yaw)) if inside else (None, None)
        base_z = float(r.d.body(self.P.base_frame).xpos[2])
        # what the trip will count: parts below the furniture near the way to where it's going (+ what stands on it)
        top = furniture_top(r.venue, (x, y), goal_xy or (x, y)) + ITEM_HEADROOM - base_z
        limit = footprint_radius(self.P) + OVERHANG_OK if inside else float("inf")

        def reach(q) -> float:  # how far this arm's low parts stick out (the trip folds the other one)
            if m is None:
                return 0.0
            pts = arm_points_base(m, self.P, qpos, q, arms=[arm])
            pts = pts[pts[:, 2] < top]
            return float(np.hypot(pts[:, 0], pts[:, 1]).max()) if len(pts) else 0.0

        for bx, by, dz in (spots or CARRY_SPOTS):
            for turn in CARRY_TURNS:
                goal = np.array([x + c * bx - s_ * side * by, y + s_ * bx + c * side * by, z_up + dz])
                Rz = mink.SO3.from_rpy_radians(0.0, 0.0, side * turn)
                end = ik.solve(goal, (Rz @ R0).wxyz, frame="world", seed=start, ignore=tuple(ignore))
                ik.set_joints(start)
                if not end.ok or reach(end.q) > limit:
                    continue  # the spot itself doesn't work: don't rehearse the way there
                delta = (R0.inverse() @ (Rz @ R0)).log()
                dist = float(np.linalg.norm(goal[:2] - p_now[:2])) + float(goal[2] - p_now[2])
                n = max(2, math.ceil(max(dist / 0.01, abs(turn) / 0.05)))
                poses = []
                for k in range(n + 1):
                    sk = k / n
                    zu = _ease(min(1.0, sk / 0.6))  # rise over the first 60 %
                    xy = _ease(max(0.0, (sk - 0.3) / 0.7))  # swing in from 30 %: a rounded corner
                    p = np.array([p_now[0] + xy * (goal[0] - p_now[0]), p_now[1] + xy * (goal[1] - p_now[1]),
                                  p_now[2] + zu * (goal[2] - p_now[2])])
                    poses.append((p, (R0 @ mink.SO3.exp(xy * delta)).wxyz))
                path = rehearse_poses(ik, start, poses, ignore=tuple(ignore))
                ik.set_joints(start)
                if path is None:
                    continue
                if reach(path[-1]) > limit:
                    continue
                return path, dist, abs(turn)
        if not inside:
            return None
        # no line in: straight up to the carry height first (rehearsed), then a fresh arm shape at a carry
        # spot (the IK from the drive's carry pose, elbow low) and a planned joint path there that keeps the
        # item upright (within CARRY_TILT), no lower than the carry height (CARRY_DIP), and the arm clear --
        # a hand that ended a pick on an awkward shape still comes in. (The plan's clearance is the arm's
        # alone: from a hand still by the table -- a pick stopped at the lift -- a joint path swept the held
        # item over the table; 12-06, the burger box pulled out of the fingers.)
        from roplay.motion.jointplan import plan_joint_path
        from roplay.runtime.navigation.posture import carry_pose

        seed = {j: v for j, v in carry_pose(self.P).q.items() if j in ik.joints}
        up_in_hand = R0.as_matrix().T @ np.array([0.0, 0.0, 1.0])
        rise_h = max(0.0, float(z_up - p_now[2]))
        n_up = max(2, math.ceil(rise_h / 0.01))
        rise = rehearse_poses(ik, start, [(np.array([p_now[0], p_now[1], p_now[2] + rise_h * k / n_up]), q_now)
                                          for k in range(n_up + 1)], ignore=tuple(ignore))
        ik.set_joints(start)
        if rise is None:
            return None
        top_q = rise[-1]
        z_floor = float(z_up) - CARRY_DIP

        def upright(q) -> bool:
            ik.set_joints({j: q[j] for j in ik.joints})
            pq, wq = ik.fk(frame="world")
            Rq = mink.SO3(np.asarray(wq)).as_matrix()
            return float((Rq @ up_in_hand)[2]) >= math.cos(CARRY_TILT) and float(pq[2]) >= z_floor

        # the end poses: from the arm as it is at the top of the rise first (it keeps its shape), else from the
        # drive's carry pose; then the one nearest the arm's shape now is planned first (ik.shape_change: a
        # flipped shoulder swung joint 1 ~2.7 rad on the way in, twin 12-06 -- not how a person carries a tray)
        from roplay.motion.ik import shape_change

        ends = []
        for bx, by, dz in (spots or CARRY_SPOTS):
            for turn in CARRY_TURNS:
                goal = np.array([x + c * bx - s_ * side * by, y + s_ * bx + c * side * by, z_up + dz])
                Rz = mink.SO3.from_rpy_radians(0.0, 0.0, side * turn)
                for sd in (top_q, seed):
                    if not sd:
                        continue
                    end = ik.solve(goal, (Rz @ R0).wxyz, frame="world", seed=sd, ignore=tuple(ignore))
                    ik.set_joints(start)
                    if end.ok and reach(end.q) <= limit:
                        ends.append((shape_change(ik.joints, top_q, end.q), len(ends), goal, turn, end.q))
                        break
        for _, _, goal, turn, q_end in sorted(ends, key=lambda e: e[:2]):
            path = plan_joint_path({arm: ik}, top_q, q_end, sync_qpos=r.d.qpos, profile=self.P, valid=upright)
            ik.set_joints(start)
            if path is not None:
                self.r._record("carry_plan", how="planned", shape_change=round(shape_change(ik.joints, top_q, q_end), 3),
                               j1_swing=round(abs(q_end[ik.joints[0]] - top_q[ik.joints[0]]), 3))
                return rise + path[1:], rise_h + float(np.linalg.norm(goal - p_now)), abs(turn)
        return None

    def _square_up(self) -> None:
        """Turn the base back to the station's heading (a pick's stance may have turned it), so
        backing away from the table goes straight out and doesn't sweep the furniture beside it."""
        if self.at is None or self.r.venue.stations[self.at].table is None:
            return
        d = (self.r.venue.stations[self.at].stand.yaw - self.r.base_pose()[2] + math.pi) % (2 * math.pi) - math.pi
        if abs(d) > SQUARE_TOL:
            self.r.shift_base(0.0, 0.0, d)

    def go_to(self, place: str) -> Receipt:
        t0 = self.r.now()
        data = {}
        try:
            if self.held:
                data["carry_err_m"] = round(self._carry(place), 4)
            self._square_up()
            self._doing(f"go_to:{place}")
            self.r.go_to_station(place, keep=self.held.arm if self.held else None)
        except PathBlocked as e:
            self.at = None
            return self._rc("go_to", "stopped", f"Stopped on the way to {place}: {e}", t0, stage="drive", data=data)
        except Interrupted as e:
            self.at = None
            return self._stopped("go_to", e, t0, f"on the way to {place}", data)
        self.activity = ""
        self.at = place
        dock = self.r.entries("dock")[-1].data if self.r.entries("dock") and self.r.venue.stations[place].table else {}
        note = "" if dock.get("ok", True) else " (couldn't see the table edge, parked by navigation)"
        data["dock"] = dock
        return self._rc("go_to", "done", f"Docked at {place}{note}.", t0, data=data)

    def _yaw(self, body: str) -> float:
        R = self.r.d.body(body).xmat.reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def perceive(self, place: str) -> List[PerceivedObject]:
        """The twin's truth for what's on `place`'s table (not what's in the hand)."""
        from roplay.sim.scene import item_extents

        out = []
        st = self.r.venue.stations[place]
        table = self.r.venue.tables[st.table] if st.table else None
        for it in self.r.scene.items:
            if self.held and it.name == self.held.item:
                continue
            if not self._on_table(it.name, table):  # where it is now, not where it started
                continue
            if not (it.graspable or it.kind == "tray"):
                continue
            p = self.r.d.body(it.name).xpos.copy()
            if it.shape == "tray":  # body origin is the base plate's centre; report the box's centre
                p[2] += -it.dims[2] / 2 + item_extents(it)[2] / 2
            out.append(PerceivedObject(object_id=it.name, label=it.kind.replace("_", " "), station=place,
                                       pose=(float(p[0]), float(p[1]), float(p[2]), self._yaw(it.name)),
                                       extents=tuple(item_extents(it)), shape=SHAPES.get(it.shape, "unknown"),
                                       roundness=tuple(it.roundness) if it.shape == "superquadric" else None,
                                       stamp=self.r.now(), source="sim_truth"))
        return out

    def _on_table(self, body: str, table) -> bool:
        """Is the body resting on this table (inside its top, a little above it)?"""
        if table is None:
            return False
        p = self.r.d.body(body).xpos
        if getattr(table, "levels", None) and hasattr(table, "holds"):  # a shelf: any of its decks
            return bool(table.holds(p))
        c, s_ = math.cos(table.pose.yaw), math.sin(table.pose.yaw)
        dx, dy = p[0] - table.pose.x, p[1] - table.pose.y
        u, v = c * dx + s_ * dy, -s_ * dx + c * dy
        top = float(table.top_at(p[0], p[1])) if hasattr(table, "top_at") else table.height  # (a tilted top too)
        return abs(u) <= table.size[0] / 2 + 0.02 and abs(v) <= table.size[1] / 2 + 0.02 and \
            top - 0.01 < p[2] < top + 0.4

    def look(self, place: str) -> Tuple[Receipt, List[PerceivedObject]]:
        t0 = self.r.now()
        if self.at != place:
            return self._rc("look", "failed", f"Can't see {place} from here: go_to {place} first.", t0), []
        objs = [o for o in self.perceive(place) if o.label != "tray"]
        from roplay.orchestrator.world import named

        say = f"Seen at {place}: {', '.join(named(o.object_id, o.label) for o in objs)}." if objs else \
            f"Nothing to pick at {place}."
        return self._rc("look", "done", say, t0), objs

    # --- pick ------------------------------------------------------------------------
    def _torso_q(self) -> Dict[str, float]:
        """The torso joints as they are now (the planner starts from these; a fixed torso keeps them)."""
        names = list(self.P.groups.get("body", []))
        return dict(zip(names, self.r.joint_positions(names), strict=True)) if names else {}

    def _arm_q(self) -> Dict[str, float]:
        return {j: v for a in self.P.arms for j, v in zip(self.P.arms[a].joints,
                                                          self.r.joint_positions(self.P.arms[a].joints), strict=True)}

    def _pick_again(self, obj: PerceivedObject) -> Receipt:
        """A pick's one retry with another grip, through `self.pick(obj)` as anyone calls it (a subclass's or a
        wrapper's pick(obj) included: they take only the item); the no-further-retry flag rides on the instance,
        not as an argument (12-12: the miss check's retry passed `_again=False` into vid2sim's wrapper, a TypeError)."""
        was, self._retrying = getattr(self, "_retrying", False), True
        try:
            return self.pick(obj)
        finally:
            self._retrying = was

    @_receipt_on_error
    def pick(self, obj: PerceivedObject, _again: bool = True) -> Receipt:
        """`_again`: if the hand doesn't get to the grasp point (the fingers never closed, nothing was
        touched), bring it in and plan once more without that grip."""
        from roplay.embodiment import make_end_effector
        from roplay.motion.grab import grab

        t0, r = self.r.now(), self.r
        _again = _again and not getattr(self, "_retrying", False)  # (a retry's own pick: no retry of its own)
        only, self.only_grip = self.only_grip, None
        avoid = self._avoid(obj)
        skill = retrieve(self.lib, obj.label)
        bp = r.base_pose()
        yaw = None if obj.shape == "cylinder" else obj.pose[3]
        sigma = self.pose_std.get(obj.object_id)
        rnd = tuple(obj.roundness) if obj.shape == "superquadric" and obj.roundness else None  # the finger fit's shape
        if skill is not None:
            plan = self.gp.plan(r.d.qpos.copy(), obj.object_id, np.array(obj.pose[:3]), 0.0, 0.0, yaw, bp, r.venue,
                                arm_q=self._arm_q(), torso_now=self._torso_q(), skill=skill, extents=obj.extents,
                                avoid=avoid, only=only, kind=obj.label, pose_std=sigma, roundness=rnd)
        else:  # no skill for this kind of item: grips from its measured shape alone
            ex = obj.extents
            width = min(ex[0], ex[1])
            from roplay.motion.shared import max_opening

            if width > max_opening(self.P, self.P.arms[next(iter(self.P.arms))].end_effector) - WIDE_MARGIN_M:
                return self._rc("pick", "failed", f"{obj.object_id} is {width * 1e3:.0f} mm across: too wide for the "
                                                  f"gripper. Nothing moved.", t0, stage="plan")
            plan = self.gp.plan(r.d.qpos.copy(), obj.object_id, np.array(obj.pose[:3]), ex[2], width, yaw, bp,
                                r.venue, arm_q=self._arm_q(), torso_now=self._torso_q(),
                                footprint=None if yaw is None else ex[:2], avoid=avoid, only=only, kind=obj.label,
                                pose_std=sigma, roundness=rnd)
        data = {"skill": skill.skill_id if skill else "shape", "plan_tried": plan.tried, "plan_notes": list(plan.notes),
                **({"avoided": sorted(avoid)} if avoid else {})}
        if getattr(plan, "search", None):  # the grasp search's stage-1 report (counts per filter, times, kept grips)
            from roplay.motion.grasp_search import report_brief

            data["search"] = report_brief(plan.search)
        if not plan.ok:
            why = plan.notes[-1] if plan.notes else "no grip found"
            if why.startswith("need a closer look"):  # not "can't reach": the eyes aren't sure enough where it is
                data["need_closer_look"] = True
                return self._rc("pick", "failed", f"Need a closer look at {obj.object_id} before picking it "
                                                  f"({why[len('need a closer look: '):]}). Nothing moved.", t0,
                                stage="plan", data=data)
            return self._rc("pick", "failed", f"Can't reach {obj.object_id} cleanly ({why}). Nothing moved.", t0,
                            stage="plan", data=data)
        opt, chk = plan.option, plan.check
        self.planned_grip = opt.name  # (a rehearsal the twin's safety check stops names the grip it refused)
        # the grip's geometry as data (base frame where the robot stood, item centre as origin): for
        # grip statistics / a learned scorer, instead of parsing grip names
        ctr = self._base_frame(np.array(obj.pose[:3]))
        data.update(grasp_tcp_base=[round(float(v), 4) for v in opt.waypoints[1].pos],
                    grasp_rel_item=[round(float(v), 4) for v in np.asarray(opt.waypoints[1].pos) - ctr],
                    approach_base=None if opt.waypoints[1].approach is None else
                    [round(float(v), 4) for v in opt.waypoints[1].approach],
                    torso_moved=round(max((abs(plan.stance.torso[j] - v) for j, v in self._torso_q().items()
                                           if j in plan.stance.torso), default=0.0), 3),
                    torso_lean={j: round(plan.stance.torso[j] - v, 3) for j, v in self._torso_q().items()
                                if j in plan.stance.torso},
                    open_m=round(plan.grip_width, 4), stall_expected_m=None if opt.stall_m is None else round(opt.stall_m, 4),
                    fit_back_m=round(opt.back_m, 4))
        from roplay.motion.grasp_search import RehearsedGrip

        geom = RehearsedGrip.of(opt, ctr, seed=plan.stance.seed)  # the grip as planned (fitted) and the arm shape it was
        # reached with: a real run replays this, not the name
        if geom is not None:
            data["grip_geom"] = geom.to_dict()
        base_z = float(r.d.body(self.P.base_frame).xpos[2])
        try:
            closed = {}  # the measured hand the moment the fingers are on it (the lift starts): the hold's frame

            def on_stage(st: str) -> None:
                if st == "lift":
                    closed["hand"] = self._tcp_now(plan.stance.arm, measured=True)
                self._doing(f"pick:{st}:{obj.object_id}")

            reach, self.replay_reach = self.replay_reach, None
            lines, self.replay_lines = self.replay_lines, None
            n_log = len(getattr(r, "log", []))
            sq = self._squeeze(obj.object_id, plan.stance.arm, opt.stall_m)  # how hard, from its weight and rigidity
            if sq is not None:
                data["squeeze"] = sq.to_dict()
            out = grab(r, self.gp.iks, plan.stance, opt, chk, bp, base_z, opt.width, item=(obj.object_id,),
                       gripper_open_m=plan.grip_width, sync=lambda: r.d.qpos, on_stage=on_stage,
                       max_grasp_err=GRASP_TOL, stall_m=opt.stall_m, squeeze_m=None if sq is None or sq.effort is not None else sq.depth_m,
                       squeeze_effort=None if sq is None else sq.effort,
                       replay_reach=None if reach is None else
                       (lambda on_stage=None: self._replay(reach, plan.stance.arm, "reach_replay", on_stage=on_stage)),
                       replay_line=None if reach is None or not lines or not any(lines.values()) else
                       (lambda label: self._replay(lines.get(label), plan.stance.arm, f"{label}_replay")),
                       replay_back=None if reach is None else
                       self._back_replay((lines or {}).get("grasp") or reach, plan.stance.arm),
                       lift=not self.lift_into_transport,
                       recheck=lambda moved: self.gp.recheck(r.d.qpos.copy(), plan.stance, opt, bp, moved, plan.touch,
                                                             plan.grip_width))
            base_chk = next((e.data for e in reversed(list(getattr(r, "log", []))[n_log:]) if e.kind == "base_check"), None)
            if base_chk is not None:
                data["base_check"] = base_chk  # where the base ended against the plan (grab.after_base_move)
            probe = next((e.data for e in reversed(list(getattr(r, "log", []))[n_log:]) if e.kind == "lift_probe"), None)
            if probe is not None:
                data["probe"] = probe  # the width trace through the lift probe and the lift's acceleration
            weighed = next((e.data for e in reversed(list(getattr(r, "log", []))[n_log:]) if e.kind == "payload"), None)
            if weighed is not None:
                data["payload"] = weighed  # the held mass from the arm's joint torques (roplay.motion.payload)
            if self.lift_into_transport and not out.get("aborted") and not out.get("probe_slip"):
                from roplay.motion.stance import world_waypoints

                up = world_waypoints(opt.waypoints, bp, base_z)[2][0]
                self._lift_pending = (plan.stance.arm, obj.object_id, np.asarray(up, float), np.asarray(chk.quat, float))
                self._lift_grip = (obj, data)  # (for the grip log, should the item not come up with that lift)
        except Interrupted as e:
            stage = self.activity.split(":")[1] if self.activity.count(":") >= 2 else "reach"
            tool = make_end_effector(r, self.P.arms[plan.stance.arm].end_effector)
            if stage in ("close", "lift", "probe", "put_back") and tool.width() > 0.005:  # fingers on it: it's in the hand
                self._hold_from_now(obj.object_id, plan.stance.arm, obj.extents, opt.width,
                                    picked_from=np.array(obj.pose[:3]) - np.array([0.0, 0.0, obj.extents[2] / 2]))
            data.update(grip=opt.name, arm=plan.stance.arm)
            self._log_grip(obj, data, "stopped")
            return self._stopped("pick", e, t0, f"picking {obj.object_id} at {stage}", data)
        self.activity = ""
        tool = make_end_effector(r, self.P.arms[plan.stance.arm].end_effector)
        if out.get("probe_slip"):
            return self._probe_slipped(obj, plan, opt, out, data, t0, _again, only)
        if out.get("base_off") is not None:
            # the base's move ended off the plan (its obstacle stop cut it short, a slip) and the grip doesn't hold from
            # there: the arm never reached, nothing was touched. Planned again from where the base is (the grip isn't
            # to blame: not marked missed, not in the grip log); a pinned grip (a real run) just stops and says why
            data.update(grip=opt.name, arm=plan.stance.arm, base_off_m=round(out["base_off"], 4))
            if _again and only is None:
                again = self._pick_again(obj)
                if again.status != "failed":
                    return again
                data["retry"] = {"say": again.say, "stage": again.stage}
            return self._rc("pick", "failed", f"The base stopped {out['base_off'] * 100:.0f} cm from where the plan put "
                                              f"it for {obj.object_id} (something in its way), and the grip doesn't "
                                              f"hold from there, so the arm didn't reach. Nothing touched it.", t0,
                            stage="reach", data=data)
        if out.get("aborted"):
            data.update(grip=opt.name, arm=plan.stance.arm, tcp_err_m={k: round(v, 4) for k, v in out.items()
                                                                         if k not in ("holding", "aborted")})
            if "stall_miss" in out:  # the fingers stalled far narrower than the plan: not on it where planned
                data["stall_warning"] = (f"the fingers stalled {out['stall_miss'] * 1e3:.0f} mm narrower than the pads "
                                         f"on {obj.object_id} would: a miss")
            self._log_grip(obj, data, "missed" if "stall_miss" in out else "no_reach")
            if _again and only is None:
                # another grip, planned from here (a stance with a base shift has made its shift),
                # on the item as it's seen now (the pads may have brushed it)
                from roplay.motion.grip_log import grip_key

                self.missed.setdefault(obj.object_id, set()).add(grip_key(opt.name))
                self._retreat(plan.stance.arm, (obj.object_id,))
                seen = [o for o in self.perceive(self.at) if o.object_id == obj.object_id] if self.at else []
                again = self._pick_again(seen[0] if seen else obj)
                if again.status != "failed":  # held it, or stopped mid-pick (maybe holding): that's the news
                    return again
                data["retry"] = {"say": again.say, "stage": again.stage}
            if "stall_miss" in out:
                what = (f"Missed {obj.object_id}: the fingers stalled {out['stall_miss'] * 1e3:.0f} mm narrower than the "
                        f"pads on it would (not where the plan put it), so let go before lifting. Backed off.")
            elif "off_pads" in out:
                what = (f"The fingers stopped {out['off_pads'] * 1e3:.0f} mm wider than the pads on {obj.object_id} "
                        f"would (an edge, not the pads), so let go before lifting. Backed off.")
            elif out.get("landed_short", 0.0) > 0.004:
                what = (f"The hand stopped {out['landed_short'] * 1e3:.0f} mm short of the grasp point on "
                        f"{obj.object_id} (landed on something), so didn't close. Backed off.")
            else:
                off = max(out.get("grasp", 0.0), out.get("grasp_meas", 0.0))
                what = (f"Couldn't reach the grasp point on {obj.object_id} ({off * 1e3:.0f} mm off), so didn't "
                        f"close. Backed off; nothing moved it.")
            return self._rc("pick", "failed", what, t0, stage="grasp", data=data)
        gap = tool.width()
        data.update(grip=opt.name, arm=plan.stance.arm, gap_m=round(gap, 4), item_width_m=round(opt.width, 4),
                    tcp_err_m={k: round(v, 4) for k, v in out.items() if k != "holding"})
        if gap >= 0.005:  # the item's size along the grip, from where the fingers stalled (payload.width_check)
            from roplay.motion.fingers import reading_offset
            from roplay.motion.payload import width_check

            data["width_check"] = width_check(gap, opt.width, opt.stall_m,
                                              reading_offset(self.P, real=not getattr(r, "sees_truth", True)))
        # where the fingers ended on it (the close's last command and its settled reading): the lift's empty-hand check
        # compares the reading after the lift with these (_came_up_check)
        st = [e.data for e in list(getattr(r, "log", []))[n_log:] if e.kind == "grasp_steps"]
        self._grip_hold = None
        if st and st[-1].get("steps"):
            cmd_m, settled_m = st[-1]["steps"][-1]
            self._grip_hold = (plan.stance.arm, obj.object_id, float(settled_m), float(cmd_m))
        # receipt checks from the skill's stages (the gate will stop mid-way on these later)
        exp = next((s.expect for s in skill.stages if s.name == "close"), None) if skill else None
        lo, hi = exp.gap_vs_contacts_m if exp and exp.gap_vs_contacts_m else (-0.02, 0.01)
        # against what the finger model says the pads stall at (the reading isn't the item's width:
        # grab already refused a stall wider than that + 3 sigma), else against the item's width
        ref = opt.stall_m if opt.stall_m is not None else opt.width
        if not out["holding"] and gap >= 0.005 and hasattr(r, "sees_in_hand"):
            # the fingers never stalled (a soft or barely-pinched item doesn't push back), but they
            # aren't shut either: look before calling it a miss
            seen = r.sees_in_hand(plan.stance.arm, obj.extents)
            data["in_hand_seen"] = seen
            if seen:
                out["holding"] = 1.0
        if not out["holding"] or gap < 0.005:  # holding = fingers stalled on it (grab's own gripper)
            tool.release()
            self._finish_lift()  # (a deferred lift: the open hand still goes up, as it always did)
            stage = "close" if gap < 0.005 else "lift"
            what = f"gripper shut empty ({gap * 1e3:.0f} mm)" if stage == "close" else "it slipped out"
            self._log_grip(obj, data, "missed" if stage == "close" else "slipped")
            return self._rc("pick", "failed", f"Missed {obj.object_id} at {stage}: {what}. Gripper open, arm above the table.",
                            t0, stage=stage, data=data)
        if not lo <= gap - ref <= hi:
            data["gap_off_m"] = round(gap - ref, 4)
            say = (f"Holding {obj.object_id}, but the grip is {abs(gap - ref) * 1e3:.0f} mm "
                   f"{'tighter' if gap < ref else 'looser'} than expected.")
        else:
            say = f"Holding {obj.object_id}."
        # how it sits in the hand: from where the hand really is now (measured joints), not the plan
        bottom = np.array(obj.pose[:3]) - np.array([0.0, 0.0, obj.extents[2] / 2])
        self.held = Held(obj.object_id, plan.stance.arm, self._bottom_in_hand(plan.stance.arm, bottom, closed.get("hand")),
                         opt.width, tuple(obj.extents), picked_from=bottom.copy())
        self.gp.iks[plan.stance.arm].held = (obj.object_id,)
        self._log_grip(obj, data, "held")
        return self._rc("pick", "done", say, t0, data=data)

    def _probe_slipped(self, obj: PerceivedObject, plan, opt, out: Dict, data: Dict, t0: float, _again: bool,
                       only) -> Receipt:
        """The lift probe (grab.lift_probe) saw the reading fall: the item is back down at the grasp point,
        the gripper open, the hand at the pre-grasp. A slip of this grip family (not tried on it again);
        with retries left (not a rehearsed grip), the next family, planned from here on the item as seen
        now. On the robot the grip is the rehearsed one: the brain's retry rehearses the next family."""
        from roplay.motion.grab import LIFT_PROBE_HOLD_S

        arm = plan.stance.arm
        p = data.get("probe") or {}
        data.update(grip=opt.name, arm=arm, item_width_m=round(opt.width, 4), slipped_at="probe",
                    tcp_err_m={k: round(v, 4) for k, v in out.items() if k not in ("holding", "probe_slip")})
        data["gap_m"] = p.get("width_min_m")
        self._log_grip(obj, data, "slipped")  # (the family goes into self.missed for this item)
        fall = float(p.get("fall_m") or 0.0)
        if fall > 0.0002:
            how = f"the width reading fell {fall * 1e3:.1f} mm" + (" to the close command" if p.get("at_cmd") else "")
        else:  # (already at the close command before it lifted: the fingers had closed on air)
            how = "the width reading was at the close command"
        how += f" lifting {p.get('up_m', 0.0) * 1e2:.1f} cm and holding {LIFT_PROBE_HOLD_S:.1f} s"
        if _again and only is None:
            self._retreat(arm, (obj.object_id,))
            seen = [o for o in self.perceive(self.at) if o.object_id == obj.object_id] if self.at else []
            again = self._pick_again(seen[0] if seen else obj)
            if again.status != "failed":
                again.data = dict(again.data or {}, probe_retry={"slipped": opt.name, "probe": p})
                return again
            data["retry"] = {"say": again.say, "stage": again.stage}
        return self._rc("pick", "failed", f"{obj.object_id} slipped at the lift probe ({how}): put it back down, "
                                          f"opened and backed off.", t0, stage="lift", data=data)

    # --- character -------------------------------------------------------------------
    def say(self, text: str) -> Receipt:
        t0 = self.r.now()
        self.r.say(text)
        return self._rc("say", "done", "Said it.", t0)

    def act(self, clip: str) -> Receipt:
        t0 = self.r.now()
        self.r._record("act", clip=clip)
        return self._rc("act", "done", f"Played {clip}.", t0)

    # --- place / discard / hand_over ---------------------------------------------------
    def _base_frame(self, p_world: np.ndarray) -> np.ndarray:
        x, y, yaw = self.r.base_pose()
        c, s_ = math.cos(yaw), math.sin(yaw)
        base_z = float(self.r.d.body(self.P.base_frame).xpos[2])
        return np.array([c * (p_world[0] - x) + s_ * (p_world[1] - y), -s_ * (p_world[0] - x) + c * (p_world[1] - y),
                         p_world[2] - base_z])

    def _held_axes(self) -> Tuple[np.ndarray, np.ndarray]:
        """The held grip's approach and finger axes in base_link (rotation kept from the pick)."""
        import mink

        R = mink.SO3(np.asarray(self._tcp_now(self.held.arm)[1])).as_matrix()
        yaw = self.r.base_pose()[2]
        c, s_ = math.cos(yaw), math.sin(yaw)
        Rb = np.array([[c, s_, 0.0], [-s_, c, 0.0], [0.0, 0.0, 1.0]]) @ R
        return Rb[:, 2], Rb[:, 1]

    def _binned_now(self) -> List[Tuple[np.ndarray, float, float]]:
        """What's in the bin besides the held item: (xy, half width, top z) each. A session's own drops
        (binned_*) where they were let go, standing (RehearsedSkills._with_binned); anything else where it is."""
        from roplay.sim.scene import item_extents

        out = []
        for i in self.r.scene.items:
            if i.name == (self.held.item if self.held else None) or not self.in_bin(i.name):
                continue
            ex = item_extents(i)
            p = np.asarray(i.pos, float) if i.name.startswith("binned_") else self.r.d.body(i.name).xpos.copy()
            top = float(p[2]) + 0.5 * ex[2]
            if i.name.startswith("binned_"):  # (standing on the floor however its spawn height was set)
                top = max(top, float(self.r.d.body("bin").xpos[2]) + float(getattr(self.r.venue.bin, "wall", 0.0) or 0.0)
                          + ex[2])
            # (its half width, not its half diagonal: the held item's side already counts its own half diagonal and
            # BIN_ITEM_GAP + 15 mm on top, more than a corner sticks out past the side)
            out.append((p[:2].copy(), 0.5 * float(min(ex[0], ex[1])), top))
        return out

    def _bin_deep_spots(self, bin_, fx: float, fy: float, z: float, margin: float, robot_xy) -> List[np.ndarray]:
        """Drop spots at height `z` (the held item's bottom, before the skill's low_z) over the bin's floor, within
        +-fx / +-fy of its middle (bin frame: where the open hand keeps the gate's gap from the walls), clear of
        what's already in the bin: the held item's footprint (`margin`) + a binned item's half width + BIN_ITEM_GAP apart,
        unless that item's top is below the held item and fingers there by the gate's gap and slack (it comes down
        over it). Nearest the robot first, at most BIN_DEEP_SPOTS."""
        from roplay.sim.gate import REHEARSE_GAP

        ons = [c for st in self.lib["drop_in_bin"].stages for c in st.constraints if c.kind == "on"]
        low_z = ons[1].offset_m[2] if len(ons) >= 2 else 0.005
        # the lowest point of the held item and the hand when it lets go: the item's bottom, or the fingertips if
        # they reach below it
        off = self._bottom_from_tcp()
        lowest = z + low_z + min(0.0, -float(off[2]) - FINGER_BELOW_TCP)
        there = self._binned_now()
        cb, sb = math.cos(bin_.pose.yaw), math.sin(bin_.pose.yaw)
        out = []
        for u in np.linspace(-fx, fx, 5):
            for v in np.linspace(-fy, fy, 3):
                sp = np.array([bin_.pose.x + cb * u - sb * v, bin_.pose.y + sb * u + cb * v, z])
                if any(np.allclose(sp, o) for o in out):  # (a band too narrow for 3 rows: one)
                    continue
                if all(np.hypot(*(sp[:2] - q)) > margin + rq + BIN_ITEM_GAP or tq + REHEARSE_GAP + BIN_LOW_SLACK_M
                       <= lowest for q, rq, tq in there):
                    out.append(sp)
        out.sort(key=lambda sp: np.hypot(sp[0] - robot_xy[0], sp[1] - robot_xy[1]))
        return out[:BIN_DEEP_SPOTS]

    def in_bin(self, item: str) -> bool:
        """Inside the bin's footprint with its lowest point below the rim: resting on the bottom or on
        other things in the bin (a sock on a can lying in an 11 cm bin has its centre above the rim)."""
        b = self.r.venue.bin
        p = self.r.d.body(item).xpos
        it = next((i for i in self.r.scene.items if i.name == item), None)
        low = 0.0 if it is None else 0.5 * min([2 * it.dims[0], it.dims[1]] if it.shape == "cylinder" else it.dims[:3])
        c, s_ = math.cos(b.pose.yaw), math.sin(b.pose.yaw)
        u = c * (p[0] - b.pose.x) + s_ * (p[1] - b.pose.y)
        v = -s_ * (p[0] - b.pose.x) + c * (p[1] - b.pose.y)
        return abs(u) < b.size[0] / 2 and abs(v) < b.size[1] / 2 and p[2] - low < b.z + b.size[2]

    def _landed(self, item: str, where: str) -> Tuple[bool, str]:
        """Did the item end up where it was put? (The robot would look; the twin checks its truth.)"""
        p = self.r.d.body(item).xpos
        up = float(self.r.d.body(item).xmat.reshape(3, 3)[2, 2])
        if not getattr(self.r, "sees_truth", True):  # the real robot: its eyes check this (A2), not yet --
            return True, "unchecked"  # _release_at then reports "done (unchecked)", never "in the bin"
        if where == "bin":
            return self.in_bin(item), "missed the bin"
        if up < math.cos(math.radians(30)):
            return False, "tipped over"
        if where == "tray":
            tray = next(i for i in self.r.scene.items if i.kind == "tray" and i.station == self.at)
            return (item in self._on(tray.name)), "landed off the tray"
        return True, ""

    def _release_at(self, tool: str, spots: List[np.ndarray], skill_id: str, touch: Tuple[str, ...],
                    what: str, where: str = "", deep: Sequence[Tuple[str, Sequence[np.ndarray]]] = ()) -> Receipt:
        """Put the held item down: for each candidate spot (world point the item's bottom should end
        on), the skill's stages give carry -> lower heights above it; the grab planner finds a stance
        + arm path (rotation kept from the pick), then carry, lower, open, rise. `deep`: levels below `spots`' height,
        deepest first, each (tag, its spots) (a bin's: just above its floor, then half way up): each level is tried,
        all of its spots, before the next and before `spots`; the hand comes over them as high as over `spots` (the
        carry heights count from there) and goes straight down. A level's options are named by its tag ("l:low0",
        "l:mid2t1"), `spots`' as before ("l:spot0"), the same in the rehearsal and the real run."""
        from roplay.embodiment import make_end_effector
        from roplay.motion.cartesian import move_tcp
        from roplay.motion.grab import SHIFT_MIN as SHIFT_MIN_PLACE
        from roplay.motion.stance import GripOption, Waypoint, world_waypoints

        t0, r, h = self.r.now(), self.r, self.held
        skill = self.lib[skill_id]
        ons = [c for st in skill.stages for c in st.constraints if c.kind == "on"]
        carry_z, low_z = (ons[0].offset_m[2], ons[1].offset_m[2]) if len(ons) >= 2 else (0.10, 0.005)
        a, f = self._held_axes()
        off = self._bottom_from_tcp()
        # after letting go, rise until the fingertips clear the item's top (a cup held round its
        # middle needs more than RETREAT_UP, or the next move clips it)
        rise0 = max(RETREAT_UP, h.extents[2] + off[2] + FINGER_BELOW_TCP + 0.04)
        rim_z = float(spots[0][2]) if spots else None
        levels = [(tag, [np.asarray(s_, float) for s_ in sp]) for tag, sp in deep if sp] + [("spot", list(spots))]
        all_spots = [sp for _, lv in levels for sp in lv]

        def rise_at(spot) -> float:
            if where != "bin":
                return rise0
            # ... and out of the bin: the fingertips over its rim (the hand left at the rim brushed it on
            # the way home)
            b = r.venue.bin
            return max(rise0, b.z + b.size[2] + 0.03 + FINGER_BELOW_TCP - float(spot[2]) - low_z + float(off[2]))
        opts = []
        # the hand may also turn about the vertical: the item stays upright, and a far spot often
        # needs the wrist turned differently than it was at the pick
        turns = HELD_TURNS  # (the tray too: straight first; the planner checks the turned fingers against what's there)
        rots = []
        for turn in turns:
            c_, s_ = math.cos(turn), math.sin(turn)
            rots.append(np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]]))
        if tool == "discard":
            # into a bin the item needn't stay upright: the hand may also tip (a steep or top-down grip
            # held as it was is often out of reach over a bin off to the side)
            for tip in (BIN_TIP, BIN_TIP_FAR):
                for ax in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                    c_, s_ = math.cos(tip), math.sin(tip)
                    x_, y_ = ax
                    K = np.array([[0.0, 0.0, y_], [0.0, 0.0, -x_], [-y_, x_, 0.0]])
                    rots.append(np.eye(3) + s_ * K + (1 - c_) * K @ K)
        far_tip = len(rots) - 4 if tool == "discard" else len(rots)  # rots[far_tip:]: tipped BIN_TIP_FAR
        # the hand comes over the spot at the skill's carry height, or (a far spot) lower: halfway down
        # to the release, still over everything there (the waypoints after it are the same)
        carry_zs = [carry_z] + ([0.5 * (carry_z + low_z)] if carry_z - low_z > 0.04 else [])
        spot_of = {}  # option name -> its spot
        for hi, cz in enumerate(carry_zs):
            for lvl, tag, i0, spot in [(lv, t, j, sp) for lv, (t, sps) in enumerate(levels) for j, sp in enumerate(sps)]:
                low = tag != "spot"
                i = i0 + hi * len(levels[lvl][1])  # (spot index within its level: "spot" at the opening as ever)
                over = cz + (rim_z - float(spot[2]) if low and rim_z is not None else 0.0)
                rise = rise_at(spot)
                for k, Rz in enumerate(rots):
                    if low and k >= len(turns):
                        continue  # (low in the bin: upright, the wrist turned at most; tipping it is for the opening)
                    o_, a_, f_ = Rz @ off, Rz @ a, Rz @ f
                    # tipped this far, the item's low corner hangs well below its bottom's centre:
                    # let go that much higher, so that corner (not the centre) is at the release height
                    dip = _corner_dip(Rz, h.extents) if k >= far_tip else 0.0
                    tcp = [spot + np.array([0, 0, z + dip]) - o_ for z in (over, low_z, low_z + rise)]
                    o = GripOption(name=f"{h.arm[0]}:{tag}{i}" + (f"t{k}" if k else ""), arm=h.arm, finger=f_,
                                   width=h.width, waypoints=[Waypoint(self._base_frame(p), a_, 15.0) for p in tcp])
                    o._deep = lvl if low else None
                    spot_of[o.name] = spot
                    opts.append(o)
        if tool in ("discard", "place") and self.only_drop is not None:  # (place: the grip trials' put-back)
            # the real run: exactly the drop the rehearsal passed with (another spot leaves the rehearsed
            # path; robot-on-twin test 12-05: the measured arm after the lift ranked spot5 over the
            # rehearsal's spot2)
            pinned, self.only_drop = self.only_drop, None
            opts = [o for o in opts if o.name == pinned]
            if not opts:
                self._finish_lift()
                return self._rc(tool, "failed", f"The rehearsed drop ({pinned}) isn't on offer now. Still holding "
                                                f"{h.item}.", t0, stage="plan")
        bp = r.base_pose()
        qpos0, arm_q0 = r.d.qpos.copy(), self._arm_q()
        lift = self._lift_path(h)
        if lift is not None:  # a lift still to come (in one motion with the carry): plan from where it ends
            for j, v in lift[-1].items():
                qpos0[int(r.m.joint(j).qposadr[0])] = v
                arm_q0[j] = v

        from roplay.motion.ik import reach_prune_on

        prune = reach_prune_on()

        def _plan(cands, checks):
            # a deep drop goes into the bin: the hand keeps its usual gap from the bin's walls and floor there (the bin
            # is only `touch` -- may be brushed -- for a release at the opening, as before)
            low = bool(cands) and getattr(cands[0], "_deep", None) is not None
            tch = tuple(t for t in touch if t != "bin") if low else touch
            # (prune_reach: spots and hand turns provably out of the arm's reach fail their check without the IK's
            # solves and restarts -- the same spots pass and fail, 12-15 rehearse_speed: the drop's search was the
            # rehearsal's biggest piece)
            return self.gp.plan_with(qpos0.copy(), cands, tch + (h.item,), min(RELEASE_OPEN_MAX_M, h.width + RELEASE_OPEN_MARGIN_M), all_spots[0],
                                     bp, r.venue, arm_q=arm_q0, torso_now=self._torso_q(), max_checks=checks,
                                     held=(h.item,) if tool == "place" else (), prune_reach=prune)

        def rot_k(o) -> int:
            t_ = re.split(r"spot|low|mid", o.name)[1]
            return int(t_.split("t")[1]) if "t" in t_ else 0

        plan, tried = None, 0
        # low in the bin first (the item let go just above the floor: it doesn't fall the bin's depth, 12-12), then at
        # the opening as before; each the same way: straight, then the wrist turned, then tipped further
        for lvl in [k for k, (tag, _) in enumerate(levels) if tag != "spot"] + [None]:
            group = [o for o in opts if getattr(o, "_deep", None) == lvl]
            if not group:
                continue
            straight = [o for o in group if rot_k(o) == 0]
            near = [o for o in group if rot_k(o) < far_tip]
            plan = _plan(straight, 4) if straight else None
            if (plan is None or not plan.ok) and len(straight) < len(near):  # only then turn (or tip) the wrist, and
                plan = _plan(near, 10)  # check more of them (the reach maps rank a held rotation coarsely)
            if (plan is None or not plan.ok) and len(near) < len(group):  # and only then tip it further
                plan = _plan([o for o in group if rot_k(o) >= far_tip], 6)
            tried += plan.tried if plan is not None else 0
            if plan is not None and plan.ok:
                break
        data = {"skill": skill_id, "plan_tried": tried}
        if plan is None or not plan.ok:
            self._finish_lift()
            why = plan.notes[-1] if plan is not None and plan.notes else "no path"
            data["at"] = self.at
            return self._rc(tool, "failed", f"Can't reach {what} with {h.item} ({why}). Still holding it.", t0,
                            stage="plan", data=data)
        st, opt = plan.stance, plan.option
        self.last_drop = opt.name  # (the rehearsal reads it: a low drop the gate stopped is tried at the opening)
        data["torso_lean"] = {j: round(st.torso[j] - v, 3) for j, v in self._torso_q().items() if j in st.torso}
        from roplay.motion.grab import bring_in

        if not bring_in(r, self.gp.iks, plan.check.tuck, r.d.qpos):
            self._finish_lift()
            return self._rc(tool, "failed", f"Can't get the free hand out of the way to reach {what}. Still holding "
                                            f"{h.item}.", t0, stage="plan", data=data)
        dx, dy, dyaw = st.shift
        if math.hypot(dx, dy) > SHIFT_MIN_PLACE or abs(dyaw) > SHIFT_MIN_PLACE:
            r.shift_base(dx, dy, dyaw)
            from roplay.motion.grab import base_moved, base_off

            # where the base ended against the plan, for the receipt (a pose read). Logged only: a drop lets go over a
            # spot with room around it and its landing is checked (_landed); a 20 cm carry re-dock ends ~1-3 cm off in
            # the twin and the old rule ran those fine. The re-check-or-stop rule is the grab's (grab.after_base_move)
            moved = base_moved(bp, r.base_pose())
            data["base_check"] = dict(planned=[round(float(v), 4) for v in st.shift],
                                      moved=[round(float(v), 4) for v in moved],
                                      off_m=round(base_off(opt, st.shift, moved), 4))
        base_z = float(r.d.body(self.P.base_frame).xpos[2])
        wps = world_waypoints(opt.waypoints, bp, base_z)
        q = np.asarray(plan.check.quat)
        ik = self.gp.iks[h.arm]
        try:
            self._doing(f"{tool}:carry:{h.item}")
            from roplay.motion.grab import joint_glide

            replay, self.replay_carry = self.replay_carry, None
            on_carry = None
            if replay and self._lift_pending is not None:
                # the real run's carry replays the rehearsed lift with it: at the top of the lift (the carry's own
                # stage mark) the same empty-hand check as the twin's merged lift (_came_up_check), else it carried an
                # empty hand on to the bin (robot 12-12 11:36)
                came_up = self._came_up_check(h)

                def on_carry(name: str) -> None:
                    if name == "carry":
                        came_up()  # (raises LiftSlip: the item stayed on the table, nothing to carry)
                    self._doing(f"{'pick' if name == 'lift' else tool}:{name}:{h.item}")

                # it starts with the lift (the carry from its top, on_carry): said as the twin's merged lift says it
                # (_transport), so a vendor trip on the way up is "at lift" (pick_guard, 12-13), not "at carry"
                self._doing(f"pick:lift:{h.item}")
            done = self._replay(replay, h.arm, "carry_how", on_stage=on_carry) if tool in ("discard", "place") else None
            if done is not None:
                self._lift_pending = None  # (the rehearsal's carry began with it when it was pending there too)
            elif self._lift_pending is not None and lift is None:
                self._finish_lift()  # can't be part of the carry: on its own first, as it was
            e_low = None
            if done is not None:  # the real run: the rehearsal's own carry (and lower, when it was one motion)
                last = {j: done[j] for j in ik.joints}
                ik.set_joints(last)
                at = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(wps[1][0], float)))
                low, self.replay_lower = self.replay_lower, None
                ran_lower = any(str(w.get("_stage", "")).startswith(f"{tool}:lower") for w in replay or [])
                if at <= 0.004 or ran_lower:
                    # it ran on to the release point: so did this. Or the rehearsal's carry and lower were one
                    # motion and its replay just ran all of it: the hand is where the rehearsal let go (the release
                    # point planned again from the real hold can be a few mm off; a fresh straight line there took
                    # the arm 101 mrad out of the tube, twin 12-06 cube_right 3). The drop check says where it lands
                    e_low = at
                elif low and (self._doing(f"{tool}:lower:{h.item}") or True) and \
                        (lowered := self._replay(low, h.arm, "lower_how")) is not None:
                    # the rehearsal's own lower, sample for sample: planned again from the real arm it took the wrist
                    # another way and left the rehearsed tube (twin 12-06: a third item's farther drop spot, joint6)
                    last = {j: lowered[j] for j in ik.joints}
                    ik.set_joints(last)
                    e_low = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(wps[1][0], float)))
                elif plan.check.q:  # onto the plan's exact start of the lower (the recording's last sample may be short of it)
                    last = joint_glide(r, ik.joints, last, plan.check.q[0]) or last
            else:
                last, e_low = self._transport(tool, h, ik, st, plan, wps, q, touch, lift)
            if e_low is None:
                self._doing(f"{tool}:lower:{h.item}")
                e_low = move_tcp(r, ik, wps[1][0], q, frame="world", speed=0.05, ignore=touch + (h.item,),
                                 sync_qpos=r.d.qpos, start_q=last)
        except LiftSlip as e:  # the item never came up with the lift: nothing was carried
            return self._lift_slipped(tool, h, e, t0, data)
        except Interrupted as e:  # still in the hand
            return self._stopped(tool, e, t0, f"carrying {h.item} to {what}", data)
        grip = make_end_effector(r, self.P.arms[h.arm].end_effector)
        self._doing(f"{tool}:release:{h.item}")
        # the arm's stream ends here (the hand holds still while the fingers open): a carry that ran on to the
        # release point left it open, and the 0.6 s wait tripped the twin's servo watchdog -- a crashed rehearsal,
        # the pick refused (twin 12-06: the second item of a request, back at the start pose)
        r.end_servo()
        grip.open_to(min(RELEASE_OPEN_MAX_M, h.width + RELEASE_OPEN_MARGIN_M))
        w_release, w_after = drop_waits()
        r.advance(w_release)
        item = h.item
        self.held = None
        self.gp.iks[h.arm].held = ()
        try:
            self._doing(f"{tool}:rise:{item}")
            e_up = self._rise_and_retreat(tool, h.arm, item, wps[2][0], q, touch)
            if e_up is None:  # no way back in one motion: up, then the retreat, as two moves
                e_up = move_tcp(r, ik, wps[2][0], q, frame="world", speed=0.08, ignore=touch + (item,),
                                sync_qpos=r.d.qpos)
                self._doing(f"{tool}:retreat:{item}")
                self._retreat(h.arm, (item,) + touch)
        except Interrupted as e:  # already let go: finish the report from here
            e_up = float("nan") if "e_up" not in dir() else e_up
            data["stopped_rising"] = round(e.at, 3)
            r.settle_time()
        self.activity = ""
        r.end_servo()  # (a retreat that ended mid-stream: the wait below would trip the twin's servo watchdog)
        r.advance(w_after)
        self.held = None
        self.gp.iks[h.arm].held = ()
        if not getattr(r, "sees_truth", True):  # the robot's model of the scene: it's where we let go
            r.believe_item_at(item, spot_of[opt.name])
            data["checked"] = False  # nobody looked yet (the eyes come in A2)
        p = r.d.body(item).xpos.copy()
        Rz = r.d.body(item).xmat.reshape(3, 3)[:, 2]
        ok, why = self._landed(item, where)
        data["at"] = self.at
        if not ok:
            self.r._record("dropped", item=item, why=why)
            data.update(holding=None, item_final=[round(float(v), 3) for v in p])  # the hand is empty now
            return self._rc(tool, "failed", f"Let go of {item} but it {why}; the hand is empty.", t0,
                            stage="release", data=data)
        data.update(spot=opt.name, low_err_m=round(e_low, 4), up_err_m=round(e_up, 4),
                    spot_xyz=[round(float(v), 3) for v in spot_of[opt.name]], item_final=[round(float(v), 3) for v in p],
                    tilt_deg=round(math.degrees(math.acos(min(1.0, abs(float(Rz[2]))))), 1))
        where_to = "in the bin" if tool == "discard" else "on " + what
        if data.get("checked") is False:
            # nobody has looked: say what was done, not where it ended up (A2's eyes check it)
            data["result"] = "done (unchecked)"
            return self._rc(tool, "done", f"Let go of {item} over {'the bin' if tool == 'discard' else what} "
                                          f"(not checked: nobody has looked yet).", t0, data=data)
        return self._rc(tool, "done", f"{item} {where_to}.", t0, data=data)

    def _finish_lift(self) -> float:
        """A lift the pick left to the transport (lift_into_transport), done now as its own move (the drop
        couldn't take it: nothing to carry, or no plan). Returns the TCP error (0 if none was pending)."""
        pend, self._lift_pending = self._lift_pending, None
        if pend is None:
            return 0.0
        from roplay.motion.cartesian import move_tcp

        arm, item, up, quat = pend
        self._doing(f"pick:lift:{item}")
        e = move_tcp(self.r, self.gp.iks[arm], up, quat, frame="world", speed=0.08, ignore=(item,),
                     sync_qpos=self.r.d.qpos)
        self.activity = ""
        return e

    def _lift_path(self, h: Held):
        """The pending lift's rehearsed line (arm joints, start first), or None (none pending / not this
        item / it can't be rehearsed). Nothing moves."""
        from roplay.motion.cartesian import straight_path

        pend = self._lift_pending
        if pend is None or pend[0] != h.arm or pend[1] != h.item:
            return None
        arm, item, up, quat = pend
        ik = self.gp.iks[arm]
        ik.sync(self.r.d.qpos)
        ik.set_joints(dict(zip(ik.joints, self.r.commanded_positions(ik.joints), strict=True)))
        p0, r0 = ik.fk(frame="world")
        path = straight_path(ik, ik.arm_q(), p0, r0, up, quat, "world", ignore=(item,))
        return path

    def _transport(self, tool: str, h: Held, ik, st, plan, wps, q, touch: Tuple[str, ...], lift=None):
        """The lift (`lift`: its rehearsed line, when the pick left it to here), the carry to over the spot,
        onto the plan's shape there and down to the release point as ONE motion (no stop between the close
        and the release): the carry's path (reach_while_leaning's, worked out first), the glide, the lower
        line (0.05 m/s mean, as before), corners rounded where that keeps the arm as clear. Returns (last arm
        joints, the lower's TCP error), or (last, None) when the lower couldn't be rehearsed from there (then
        only the lift, the carry and the glide ran, as before)."""
        from roplay.motion import timing
        from roplay.motion.cartesian import PEAK, TCP_TURN, straight_path
        from roplay.motion.grab import REHEARSED_MAX, blend_corners, corners_of, reach_while_leaning
        from roplay.robot import speed_policy

        r = self.r
        self._lift_pending = None
        names, rows = reach_while_leaning(r, self.gp.iks, st.torso, h.arm, wps[0][0], q, speed=0.10,
                                          sync_qpos=r.d.qpos, ignore=(h.item,), dry=True,
                                          start_q={h.arm: dict(lift[-1])} if lift else None)
        start = dict(zip(names, r.commanded_positions(names), strict=True))
        W = [start] + [{**start, **{j: w[j] for j in ik.joints}} for w in (lift or [])[1:]]
        k_lift = len(W) - 1
        W += [dict(zip(names, map(float, row))) for row in rows]
        k_carry = len(W) - 1
        end = {j: W[-1][j] for j in ik.joints}
        if plan.check.q and max(abs(plan.check.q[0][j] - end[j]) for j in ik.joints) <= REHEARSED_MAX:
            W.append({**W[-1], **{j: plan.check.q[0][j] for j in ik.joints}})  # onto the plan's shape
        k_glide = len(W) - 1
        ik.sync(r.d.qpos)
        ik.set_joints({j: W[-1][j] for j in ik.joints})
        p0, r0 = ik.fk(frame="world")
        lower = straight_path(ik, ik.arm_q(), p0, r0, np.asarray(wps[1][0], float), np.asarray(q, float), "world",
                              ignore=touch + (h.item,))
        e_low = None
        if lower is not None:
            ik.set_joints(dict(lower[-1]))
            e_low = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(wps[1][0], float)))
            W += [{**W[-1], **{j: w[j] for j in ik.joints}} for w in lower[1:]]
        src = np.arange(len(W), dtype=float)
        rounded = 0
        cs = [c for c in corners_of(W) if c == k_lift or k_carry - 1 <= c <= k_glide]
        if cs:  # the carry flows onto the plan's shape and into the lower (the lower's last 70 % stays straight)
            rest = float(sum(max(abs(b[j] - a[j]) for j in ik.joints) for a, b in zip(W[k_glide:], W[k_glide + 1:])))
            W, rounded, src = blend_corners(self.gp.iks, W, cs, r.d.qpos, ignore=(h.item,),
                                            after_max={k_glide: 0.3 * rest} if rest > 0 else None)
        A = np.array([[w[n] for n in names] for w in W], float)
        poses = [ik.fk({j: w[j] for j in ik.joints}, frame="world") for w in W]
        caps = np.full(len(W) - 1, np.inf)
        classes = []  # speed classes (roplay.robot.speed_policy): lift-off and lower approach, the carry transit
        g0 = int(np.argmax(src >= k_glide)) if np.any(src >= k_glide) else len(W) - 1
        tail = set()  # the carry's last approach_dist_m before the glide / lower: approach (homing in over the spot)
        if g0 > 0:
            near_end = timing.tail_classes(poses[:g0 + 1], speed_policy.approach_dist(r.profile))
            tail = {i for i, c in enumerate(near_end) if c == "approach"}
        for i in range(len(W) - 1):
            if src[i] >= k_glide:  # the lower (and the rounding into it)
                caps[i] = timing.tcp_caps(poses[i:i + 2], PEAK * 0.05, PEAK * TCP_TURN, A[i:i + 2])[0]
                classes.append("approach")
            elif src[i + 1] <= k_lift:  # the lift (0.08 m/s mean, as before)
                caps[i] = timing.tcp_caps(poses[i:i + 2], PEAK * 0.08, PEAK * TCP_TURN, A[i:i + 2])[0]
                classes.append("approach")
            elif src[i + 1] <= k_carry:  # the carry's hand line (0.10 m/s mean)
                caps[i] = timing.tcp_caps(poses[i:i + 2], PEAK * 0.10, PEAK * TCP_TURN, A[i:i + 2])[0]
                classes.append("approach" if i in tail else "transit")
            else:  # the glide onto the plan's shape
                classes.append("approach" if i in tail else "transit")
        marks = {}
        if k_lift > 0:  # it starts with the lift, and is the carry from the top of it
            self._doing(f"pick:lift:{h.item}")
            came_up = self._came_up_check(h)

            def top_of_lift():
                came_up()  # (raises LiftSlip: the item stayed on the table, nothing to carry)
                self._doing(f"{tool}:carry:{h.item}")
            marks[int(np.argmax(src >= k_lift))] = top_of_lift
        if lower is not None:
            marks[int(np.argmax(src >= k_glide))] = lambda: self._doing(f"{tool}:lower:{h.item}")
        r._record("transport", merged=(["lift"] if k_lift > 0 else []) + ["carry", "glide"]
                  + (["lower"] if lower is not None else []), rounded=rounded)
        timing.stream(r, names, A, sd_max=caps, marks=marks, classes=classes)
        last = {j: W[-1][j] for j in ik.joints}
        ik.set_joints(last)
        return last, e_low

    def _came_up_check(self, h: Held):
        """A check to run at the top of a lift that starts now: did the item rise with the hand? Where the item can be
        seen (the twin: `sees_truth`) it raises LiftSlip when the item rose less than LIFT_SHARE of what the hand did --
        the pick's own lift ends with the same question (is it still in the fingers); a lift merged into the carry
        never asked, so a grip that let go at the lift carried on to the bin with an empty hand and read as "the held
        item touched the table in the carry; missed the bin". On the real robot (no truth to read) and in the twin
        alike, the fingers say it too: the reading after the lift closed more than LIFT_EMPTY_SHARE of the way from
        where they settled on the item to the close's last command (the drive keeps pushing in: an empty hand closes
        onto that command) = the hand is empty. Robot 12-12 11:36: a full can stayed on the table at the lift, the
        fingers closed on air and the run carried on to the bin ("let go over the bin, not checked")."""
        r = self.r
        from roplay.embodiment import make_end_effector

        gh = self._grip_hold if self._grip_hold is not None and self._grip_hold[:2] == (h.arm, h.item) else None
        tool = make_end_effector(r, self.P.arms[h.arm].end_effector) if gh is not None else None

        def fingers() -> None:
            if gh is None:
                return
            settled, cmd = gh[2], gh[3]
            w = float(tool.width())
            if w < cmd + LIFT_EMPTY_SHARE * (settled - cmd):
                r._record("lift_empty", item=h.item, reading_m=round(w, 4), settled_m=round(settled, 4), cmd_m=round(cmd, 4))
                raise LiftSlip(f"the fingers closed to {w * 1e3:.1f} mm after the lift (they had settled on {h.item} at "
                               f"{settled * 1e3:.1f} mm, command {cmd * 1e3:.1f}): the hand is empty", r.now())

        if not getattr(r, "sees_truth", True):
            return fingers
        tcp = r.d.site(f"{self.P.arms[h.arm].end_effector}_tcp")  # (the twin's own hand: read, nothing solved or set)
        z_item, z_hand = float(r.d.body(h.item).xpos[2]), float(tcp.xpos[2])

        def check() -> None:
            up_hand = float(tcp.xpos[2]) - z_hand
            up_item = float(r.d.body(h.item).xpos[2]) - z_item
            if up_hand > LIFT_MIN_M and up_item < LIFT_SHARE * up_hand:
                raise LiftSlip(f"{h.item} rose {up_item * 1e3:.0f} mm of the hand's {up_hand * 1e3:.0f} mm", r.now())
            fingers()  # (the real robot's check, rehearsed: what it would say there)
        return check

    def _lift_slipped(self, tool: str, h: Held, e: LiftSlip, t0: float, data: dict) -> Receipt:
        """The receipt for a LiftSlip: the hand is empty and open above the table, the grip logged as slipped (its
        family isn't tried on this item again), said as the pick's own lift says it."""
        from roplay.embodiment import make_end_effector

        r = self.r
        self.held = None  # (first: nothing below may count the item as held)
        self.gp.iks[h.arm].held = ()
        self.activity = ""
        r.end_servo()
        r.settle_time()
        make_end_effector(r, self.P.arms[h.arm].end_effector).release()
        pick, self._lift_grip = self._lift_grip, None
        if pick is not None and pick[0].object_id == h.item:
            held = next((rec for rec in reversed(self.grip_log.records)
                         if rec.get("item") == h.item and rec.get("result") == "held"), None)
            if held is not None and self.grip_log.path is None:
                self.grip_log.records.remove(held)  # (kept in memory only: the pick's "held" becomes this "slipped")
            # (a file is append-only: the record says it replaces the pick's "held"; GripLog drops that one on load)
            self._log_grip(pick[0], dict(pick[1], slipped_at="lift",
                                         **({"replaces_held": held.get("t")} if held is not None and self.grip_log.path else {})),
                           "slipped")  # (and its family: not on this item again)
        p = r.d.body(h.item).xpos
        data = dict(data, slipped_at="lift", why=e.reason, holding=None, at=self.at,
                    item_final=[round(float(v), 3) for v in p])
        return self._rc(tool, "failed", f"Missed {h.item} at lift: it slipped out. Gripper open, arm above the table.", t0,
                        stage="lift", data=data)

    def _back_replay(self, seg: Optional[List[Dict[str, float]]], arm: str):
        """grab's `replay_back` for a real run: streams the rehearsed line in (`seg`, the rehearsed motion that ended
        at the grasp), reversed back to the pre-grasp (grab.reversed_line cuts it), through _replay -- only if it
        starts where the arm is commanded now. None without a segment."""
        if not seg:
            return None

        def back(samples):
            return self._replay(samples, arm, "back_off_replay") if samples else None

        back.seg = seg
        return back

    def _replay(self, seg: Optional[List[Dict[str, float]]], arm: str, kind: str,
                on_stage=None) -> Optional[Dict[str, float]]:
        """Stream a rehearsed segment (rehearse.rehearsed_segment) on this robot, if it starts where the arm
        is now (REPLAY_START_TOL): the arm's joints and every other arm / torso joint that moves in it.
        Samples with times ("_t", the rehearsal's commands) go out one per servo tick, the rehearsal's own
        timing (a pause in it is held as long); without, the waypoints are timed as any other path. The
        last waypoint, or None (nothing moved) when there's no segment for `arm` or it starts elsewhere."""
        ik = self.gp.iks[arm]
        if not seg or not all(j in seg[0] for j in ik.joints):
            return None
        from roplay.motion import timing
        from roplay.motion.jointplan import stream_joint_path

        body = list(self.P.groups.get("body", [])) if hasattr(self.P, "groups") else []
        others = [j for k in self.gp.iks.values() for j in k.joints if j not in ik.joints] + body
        js = list(ik.joints) + [j for j in others if j in seg[0] and any(abs(w[j] - seg[0][j]) > 1e-9 for w in seg)]
        now = dict(zip(js, self.r.commanded_positions(js), strict=True))
        off = max(abs(now[j] - seg[0][j]) for j in js)
        timed = "_t" in seg[0]
        how, k0 = "replay", 0
        if off > REPLAY_START_TOL:
            # the segment starts earlier on the rehearsed motion than where the arm is (a stage blended into the
            # one before it: the drop's lower recorded from the start of the carry it ran on from, while the
            # carry's own replay ended part way). Replay from the rehearsed sample the arm is at, if one is
            # within REPLAY_START_TOL: the rest of the same commands, never a path planned again (twin 12-06,
            # cube_right 3: the lower planned afresh from there left the 100 mrad tube on joint 2)
            Q = np.array([[w[j] for j in js] for w in seg], float)
            d = np.abs(Q - np.array([now[j] for j in js])).max(axis=1)
            k = int(np.argmin(d))
            if d[k] <= REPLAY_START_TOL and k < len(seg) - 1:
                how, k0, off = "replay_from", k, float(d[k])
        self.r._record(kind, how=how if off <= REPLAY_START_TOL else "replay_refused",
                       start_off_mrad=round(off * 1e3, 1), timed=timed, **({"from_sample": k0} if k0 else {}))
        if off > REPLAY_START_TOL:
            return None
        seg = seg[k0:]
        from roplay.robot.safety import project_to_safe

        # the twin overshoots caps by a hair (measured joints); a timed segment is the rehearsal's own commands, which
        # timing.stream already kept CLIP_HAIR inside: projected with the same hair, so a joint the rehearsal ran up
        # to its range is not cut short mid-motion (the default 2 mrad margin stopped a moving wrist in one tick:
        # 2-4.6 rad/s^2, twin 12-08)
        path = [project_to_safe(self.P, {j: w[j] for j in js}, margin=timing.CLIP_HAIR if timed else 0.002)
                for w in seg]
        Q = np.array([[now[j] for j in js]] + [[p[j] for j in js] for p in path], float)
        lim = timing.limits_for(self.r)  # (lim.cap: the cap this robot enforces now; a faster rehearsal is re-timed)
        steps = np.abs(np.diff(Q[1:], axis=0)).max(axis=1) if len(Q) > 2 else np.zeros(0)
        link = timing.link_for(self.r, js)
        fast_link = bool(link and len(Q) > 2 and float(np.max(link[0](Q[1:]))) > link[1] * lim.dt)
        from roplay.sim.rehearse import REST_STEP

        # replayed from part way (`replay_from`) where the rehearsal was already moving: the lead-in arrives at rest
        # and the next tick would be the rehearsal's full speed (a one-tick jump in speed): timed again instead
        mid_motion = bool(k0 and len(steps) and float(steps[0]) > REST_STEP)
        if not timed or fast_link or mid_motion or (len(steps) and float(steps.max()) > timing.SAFE_SHARE * lim.cap * lim.dt):
            # waypoints only (an older recording), or a step the rule wouldn't take (a vendor move in it, a link
            # point faster than NEAR's link speed here), or joined mid-motion: the same waypoints, timed as any other
            # path
            stream_joint_path(self.r, [now] + path)
            return {**dict(seg[-1]), **path[-1]}
        lead = timing.time_path(Q[:2], lim, link=link) if float(np.abs(Q[1] - Q[0]).max()) > 1e-9 else np.zeros((0, len(js)))
        ticks = list(lead)  # onto its first sample (it starts within REPLAY_START_TOL of here)
        stages = {}  # tick -> the stage the rehearsal began there (mid-motion): begun here at the same tick
        ts = [float(w["_t"]) for w in seg]
        for k, q in enumerate(Q[1:]):
            if k:  # a pause in the rehearsal (the arm held still): held as long here
                ticks += [Q[k]] * max(0, min(int(round((ts[k] - ts[k - 1]) / lim.dt)) - 1, int(REPLAY_HOLD_MAX_S / lim.dt)))
            if k and seg[k].get("_stage"):
                stages[len(ticks)] = seg[k]["_stage"]
            ticks.append(q)
        adv = timing.lookahead(self.r, js, ticks, lim)  # None unless the robot runs ahead of its plan (RealG2)
        C, P, off = (ticks, None, 0) if adv is None else adv
        for i in range(len(C)):
            if i - off in stages:  # (by the plan: the rehearsal's tick)
                st = stages[i - off]
                if on_stage is not None and str(st).count(":") >= 1:
                    on_stage(str(st).split(":")[1])  # (the caller's own stage hook, e.g. grab's)
                else:
                    self._doing(st)
            if adv is None:
                self.r.servo(js, [float(v) for v in C[i]])
            else:  # the commands run ahead of the rehearsed plan; RealG2 checks both
                self.r.servo(js, [float(v) for v in C[i]], plan=[float(v) for v in P[i]])
        self.r.end_servo()
        return {**dict(seg[-1]), **path[-1]}

    def _rise_and_retreat(self, tool: str, arm: str, item: str, up, quat, touch: Tuple[str, ...]) -> Optional[float]:
        """After letting go: the hand straight up to `up` (out of the bin / off the item), then back to the
        rest pose, as ONE motion (no stop at the top). The real run replays the rehearsal's (it began at
        the rise). Returns the rise's TCP error, or None (nothing moved: the caller does it in two moves)."""
        from roplay.motion import timing
        from roplay.motion.cartesian import PEAK, TCP_TURN, straight_path
        from roplay.motion.grab import blend_corners, corners_of

        r, ik = self.r, self.gp.iks[arm]
        seg = self.replay_retreat
        if seg:
            if not str(seg[0].get("_stage", "")).startswith(f"{tool}:rise"):
                return None  # the rehearsal's retreat began at rest after its rise: two moves, as it did
            self.replay_retreat = None
            return 0.0 if self._replay(seg, arm, "retreat_how") is not None else None
        ik.sync(r.d.qpos)
        now = dict(zip(ik.joints, r.commanded_positions(ik.joints), strict=True))
        ik.set_joints(now)
        p0, r0 = ik.fk(frame="world")
        rise = straight_path(ik, ik.arm_q(), p0, r0, np.asarray(up, float), np.asarray(quat, float), "world",
                             ignore=touch + (item,))
        if rise is None:
            return None
        ik.set_joints(dict(rise[-1]))
        e_up = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(up, float)))
        path, how = self._retreat_path(arm, (item,) + touch, now=dict(rise[-1]))
        if path is None:
            return None
        W = [dict(w) for w in rise] + [{j: w[j] for j in ik.joints} for w in path[1:]]
        k0 = len(rise) - 1
        src = np.arange(len(W), dtype=float)
        rounded = 0
        if k0 in corners_of(W):  # the rise flows into the way home where that keeps the arm as clear
            loose = tuple(n for n in (item,) + touch if not n.startswith(("table", "bin")))
            W, rounded, src = blend_corners(self.gp.iks, W, [k0], r.d.qpos, ignore=loose)
        A = np.array([[w[j] for j in ik.joints] for w in W], float)
        caps = np.full(len(W) - 1, np.inf)
        rise_n = int(np.argmax(src >= k0))
        if rise_n > 0:  # the rise at its own hand speed (0.08 m/s mean, as before); the way home: joints only
            caps[:rise_n] = timing.tcp_caps([ik.fk(w, frame="world") for w in W[:rise_n + 1]], PEAK * 0.08,
                                            PEAK * TCP_TURN, A[:rise_n + 1])
        classes = ["approach"] * rise_n + ["transit"] * (len(W) - 1 - rise_n)  # out of the bin, then home
        self.r._record("retreat_how", how=how, merged="rise", rounded=rounded)
        timing.stream(r, ik.joints, A, sd_max=caps, classes=classes,
                      marks={rise_n: lambda: self._doing(f"{tool}:retreat:{item}")})
        ik.set_joints(W[-1])
        return e_up

    def _retreat(self, arm: str, ignore: Tuple[str, ...] = ()) -> float:
        """The skills' retreat stage: bring the (empty) hand back in close to the body at its
        current height, out of the way of whatever the robot does next."""
        p, q = self._tcp_now(arm)
        replay, self.replay_retreat = self.replay_retreat, None
        # the real run: the rehearsal's retreat and way home, sample for sample (planning it again from the
        # measured state found a different path: robot day 12-05, the wrist turned the other way and left the
        # rehearsed tube after the drop)
        if self._replay(replay, arm, "retreat_how") is not None:
            return 0.0
        path, how = self._retreat_path(arm, ignore)
        if how is not None:
            from roplay.motion.jointplan import stream_joint_path

            self.r._record("retreat_how", how=how if path is not None else "carry_search")
            if path is not None:
                stream_joint_path(self.r, path, classes="transit")  # (the empty hand home: free space)
                return 0.0
        return self._retreat_carry(arm, ignore, p, q)

    def _retreat_path(self, arm: str, ignore: Tuple[str, ...] = (), now: Optional[Dict[str, float]] = None):
        """The way back to the rest pose (when there is one) from `now` (default: the arm's commanded
        joints): (joint path, "line" | "joints" | "planned"), or (None, "carry_search") when none is
        clear, or (None, None) without a rest pose. "planned" (a stationary robot only: the mobile
        retreat is as it was): a planned joint path when neither straight way is clear. Nothing moves."""
        ik = self.gp.iks[arm]
        if not (self.rest and all(j in self.rest for j in ik.joints)):
            return None, None
        # a rest pose to go back to (the start pose at a table): straight there in joint space, or
        # around what's in the way by a planned joint path -- the way a person lowers the arm,
        # not a hand pulled along a line in a held rotation (that raised the elbow over the head)
        import mink

        from roplay.motion.cartesian import rehearse_poses
        from roplay.motion.grab import REHEARSED_MAX, joint_reach_clear

        now = dict(now) if now is not None else dict(zip(ik.joints, self.r.commanded_positions(ik.joints), strict=True))
        goal = {j: self.rest[j] for j in ik.joints}
        if self.wait_ready:  # more to do at this table: the ready pose by it, when one passes (else rest, as ever)
            from roplay.motion.ready import ready_pose

            why: Dict = {}
            rq = ready_pose(self, arm, now, goal, why)
            self.r._record("ready_pose", ok=rq is not None, **{k: v for k, v in why.items() if k != "tried"})
            if rq is not None:
                goal = rq
                self.rest_used = dict(goal)
                loose = tuple(n for n in ignore if not n.startswith(("table", "bin")))
                if joint_reach_clear(self.gp.iks, now, goal, self.r.d.qpos, ignore=loose):
                    # the ready pose was solved from this very arm shape: one joint-space swing there is the
                    # shortest way (the lead joint's change sets the time) and the arm keeps its shape
                    return [now, goal], "joints"
        self.rest_used = dict(goal)
        lp = getattr(self, "leg_planner", None)  # (a split rehearsal's cuRobo service, step 4; else None: today's)
        if lp is not None:
            cur = lp.retreat(self.gp.iks, arm, now, goal, self.r.d.qpos,
                             ignore=tuple(n for n in ignore if not n.startswith(("table", "bin"))))
            if cur is not None:
                return cur, "curobo"
        ik.sync(self.r.d.qpos)
        p, q = ik.fk(now, frame="world")
        # first choice: the hand back along a line to where the rest pose puts it, the IK keeping
        # the elbow low the whole way, then a short glide onto the rest angles
        ik.sync(self.r.d.qpos)
        p1, q1 = ik.fk(goal, frame="world")
        ik.set_joints(now)
        R0 = mink.SO3(np.asarray(q))
        d = (R0.inverse() @ mink.SO3(np.asarray(q1))).log()
        # up out of the bin / away from the table first (as far as the home pose is higher, at least
        # RETREAT_UP), then along the line home
        from roplay.motion.cartesian import PATH_TOL

        # (only the item just let go of may be touched: not the bin or the table it's in / on)
        loose = tuple(n for n in ignore if not n.startswith(("table", "bin")))
        path = None
        for up in (max(RETREAT_UP, min(float(p1[2] - p[2]), 0.25)), 0.0):
            pu = p + np.array([0.0, 0.0, up])
            nu = max(1, math.ceil(up / 0.01))
            n = max(2, math.ceil(max(float(np.linalg.norm(p1 - pu)) / 0.01, float(np.linalg.norm(d)) / 0.05)))
            poses = [(p + _ease(k / nu) * (pu - p), np.asarray(q)) for k in range(nu + 1)] if up else [(p, np.asarray(q))]
            poses += [(pu + _ease(k / n) * (p1 - pu), (R0 @ mink.SO3.exp(_ease(k / n) * d)).wxyz)
                      for k in range(1, n + 1)]
            path = rehearse_poses(ik, now, poses, ignore=loose, natural=True, tol=PATH_TOL)
            ik.set_joints(now)
            if path is not None:
                break
        ik.set_joints(now)
        how = "line"
        if path is not None and max(abs(path[-1][j] - goal[j]) for j in ik.joints) <= REHEARSED_MAX \
                and joint_reach_clear(self.gp.iks, path[-1], goal, self.r.d.qpos, ignore=loose):
            path = path + [goal]
        elif joint_reach_clear(self.gp.iks, now, goal, self.r.d.qpos, ignore=loose):
            # (the item just let go of doesn't count: the twin has it fallen into the bin, the real
            # robot's mirror where it was let go or picked -- the real retreat then left the rehearsed one)
            path, how = [now, goal], "joints"
        elif not self.gp.allow_base and (path := self._planned_home(now, goal, loose)) is not None:
            how = "planned"
        else:
            path, how = None, "carry_search"  # (a hand that starts in a bin or by a wall: the carry search lifts it out first)
        return path, how

    def _planned_home(self, now: Dict[str, float], goal: Dict[str, float], loose: Tuple[str, ...]):
        """A stationary robot's empty hand: a planned joint path to the rest pose (jointplan, every
        pose checked on the IKs' own models, all arms), the way rehearse._home goes home. Without it a
        way home the straight checks refused fell to the carry search -- spots by the body for a hand
        that will drive, after the item is already in the bin -- and then home was planned anyway
        (12-05 cube look: 24 of the rehearsal's 38 s). The straight checks refuse more than the move
        needs: they hold every arm, the still one too, to the full planning gap, and the other arm
        resting 22.9 mm from a seen obstacle (the gate wants 20) failed every straight way home; the
        planner keeps the full gap except where an end itself is closer, as it does for the way home
        already. Every pose also keeps the gate's unseen-space rule (stance._unseen, as a grip's reach does,
        when the rehearsal hands the planner its keepout): the planner is free to pick any arm shape, and
        the way out of a 12-05 cube slip that the carry search took (the empty hand swung in by the body)
        put arm_r_link5 20 mm into space the head didn't see -- the gate refused the whole rehearsal at
        "home". None: no such path (the caller searches as before). Nothing moves."""
        from roplay.motion.jointplan import plan_joint_path

        arm = next((a for a, k in self.gp.iks.items() if all(j in now for j in k.joints)), None)
        valid = None
        if arm is not None and getattr(self.gp, "keepout", None) is not None:
            qpos = self.r.d.qpos.copy()
            valid = lambda q: self.gp._unseen(arm, [q], qpos, now) is None  # noqa: E731
        return plan_joint_path(self.gp.iks, now, goal, sync_qpos=self.r.d.qpos, profile=self.P, ignore=loose,
                               valid=valid)

    def _retreat_carry(self, arm: str, ignore: Tuple[str, ...], p, q) -> float:
        """The retreat without a rest pose or a clear way to it: the hand in by the body (a carry spot)."""
        from roplay.motion.cartesian import move_tcp

        ik = self.gp.iks[arm]
        # the carry search's rise-then-swing-in, the wrist free to turn about the vertical (a held
        # rotation can be out of reach near the body: the arm went up over the head to keep it)
        # first the carry spots by the body, then partway from the hand toward the shoulder (from a
        # deep crouch at a table the spots by the hip can be out of reach)
        x, y, yaw = self.r.base_pose()
        c, s_ = math.cos(yaw), math.sin(yaw)
        side = 1.0 if arm.startswith("l") else -1.0
        hx, hy = c * (p[0] - x) + s_ * (p[1] - y), -s_ * (p[0] - x) + c * (p[1] - y)
        sh = ik.cfg.get_transform_frame_to_world(ik.shoulder_body, "body").translation()
        sx, sy = c * (sh[0] - x) + s_ * (sh[1] - y), -s_ * (sh[0] - x) + c * (sh[1] - y)
        toward = [(hx + f * (sx - hx), side * (hy + f * (sy - hy)), dz) for f in RETREAT_FRACS for dz in (0.0, 0.05)]
        found = self._carry_path(ik, arm, p, np.asarray(q), max(p[2], CARRY_MIN_Z - 0.1), ignore,
                                 spots=list(CARRY_SPOTS) + toward, inside=False)
        if found is not None:
            from roplay.motion.cartesian import servo_path

            path, dist, ang = found
            servo_path(self.r, ik, path, dist, ang, speed=CARRY_SPEED, classes="transit")
            return 0.0
        if self.held is None or self.held.arm != arm:
            # an empty hand needn't keep its rotation: no line in from an arm a far reach left at its joint limits
            # (12-16, demo-2 soda put on the tray from a lean: joints 3 and 7 at their limits) -> the drive's carry
            # pose by a planned joint path, clear of everything as every planned arm move is (jointplan's own gap)
            from roplay.motion.jointplan import plan_joint_path, stream_joint_path
            from roplay.runtime.navigation.posture import carry_pose

            now = dict(zip(ik.joints, self.r.commanded_positions(ik.joints), strict=True))
            goal = {j: v for j, v in carry_pose(self.P).q.items() if j in ik.joints}
            if len(goal) == len(ik.joints):
                path = plan_joint_path({arm: ik}, now, goal, sync_qpos=self.r.d.qpos, profile=self.P,
                                       ignore=tuple(ignore))
                ik.set_joints(now)
                if path is not None:
                    self.r._record("retreat_how", how="carry_pose_planned")
                    stream_joint_path(self.r, path, classes="transit")
                    return 0.0
        x, y, yaw = self.r.base_pose()
        side = 1.0 if arm.startswith("l") else -1.0
        bx, by = CARRY_XY[0], side * CARRY_XY[1]
        c, s_ = math.cos(yaw), math.sin(yaw)
        target = np.array([x + c * bx - s_ * by, y + s_ * bx + c * by, max(p[2], CARRY_MIN_Z - 0.1)])
        return move_tcp(self.r, self.gp.iks[arm], target, np.asarray(q), frame="world", sync_qpos=self.r.d.qpos,
                        ignore=ignore, classes="transit")

    def _surface_spots(self, where: str) -> Tuple[List[np.ndarray], Tuple[str, ...], str]:
        """Free spots (world points on the surface) for the held item at `where`, best first."""
        h = self.held
        foot = 0.5 * float(np.hypot(*h.extents[:2]))  # the held item's footprint radius
        others = [o for o in self.perceive(self.at) if o.object_id != h.item]
        if where == "tray":
            tray = next(o for o in self.perceive(self.at) if o.label == "tray")
            it = next(i for i in self.r.scene.items if i.name == tray.object_id)
            cx, cy, cz = self.r.d.body(it.name).xpos
            yaw = self._yaw(it.name)
            top = cz + it.dims[2] / 2
            # packing lives in roplay/sim/placement.py (demo-2 twin session): exact footprints, a
            # free strip for the hand-over's rim pinch, corners first
            from roplay.sim.placement import Footprint, hand_shape, held_shape, tray_spots
            from roplay.sim.scene import TRAY_RIM

            held_it = next((i for i in self.r.scene.items if i.name == h.item), None)
            shape = held_it.shape if held_it else "box"
            fps = [Footprint(xy=(o.pose[0], o.pose[1]), yaw=o.pose[3],
                             radius=o.extents[0] / 2 if o.shape == "cylinder" else None,
                             size=None if o.shape == "cylinder" else tuple(o.extents[:2]))
                   for o in others if o.label != "tray"]
            x, y, byaw = self.r.base_pose()
            side = 0.2 if h.arm.startswith("l") else -0.2  # the holding arm's shoulder, roughly
            shoulder = (x - math.sin(byaw) * side, y + math.cos(byaw) * side)
            inner = (it.dims[0] - 2 * TRAY_RIM[0], it.dims[1] - 2 * TRAY_RIM[0])
            appr, fing = self._held_axes()  # approach and finger axes in base_link
            c_, s_ = math.cos(byaw), math.sin(byaw)
            f_world = (c_ * fing[0] - s_ * fing[1], s_ * fing[0] + c_ * fing[1])
            a_world = (c_ * appr[0] - s_ * appr[1], s_ * appr[0] + c_ * appr[1], appr[2])
            held = held_shape(h.extents, shape, min(RELEASE_OPEN_MAX_M, h.width + RELEASE_OPEN_MARGIN_M), f_world)  # opened to let go
            spots = tray_spots((cx, cy), yaw, inner, top, held, fps, (x, y), reach_from=shoulder,
                               hand=hand_shape(a_world), n=10)
            return spots, (it.name,), "the tray"
        else:
            tbl = self.r.venue.tables[self.r.venue.stations[where].table]
            x, y, yaw = self.r.base_pose()
            c, s_ = math.cos(yaw), math.sin(yaw)
            # the surface it goes on: the one it was picked from when that was here (a shelf deck),
            # else the top
            z = tbl.height
            if h.picked_from is not None and hasattr(tbl, "surface_under") and tbl.holds(
                    np.asarray(h.picked_from) + np.array([0.0, 0.0, 0.02])):
                z = tbl.surface_under(float(h.picked_from[2]) + 0.01) or tbl.height
            cands = []
            for fwd in (0.62, 0.70):
                for side in (-0.20, -0.10, 0.0, 0.10, 0.20):
                    cands.append(np.array([x + c * fwd - s_ * side, y + s_ * fwd + c * side, z]))
            touch = (f"table_{tbl.name}",)
            what = where
        def gap(p):
            return min([np.hypot(*(np.array(o.pose[:2]) - p[:2])) - 0.5 * max(o.extents[:2]) for o in others] + [9.0])
        free = [p for p in cands if gap(p) > foot + 0.02]
        x, y, _ = self.r.base_pose()
        if where == "tray":  # far side first: the robot's edge stays free for the push
            free.sort(key=lambda p: -np.hypot(p[0] - x, p[1] - y))
        else:
            free.sort(key=lambda p: -gap(p))
            back = h.picked_from
            if back is not None and abs(back[2] - cands[0][2]) < 0.02 and gap(back) > foot:
                free = [back.copy()] + free[:3]  # where it was picked from: reached just now, and was free
                if self.put_back_only:  # the grip trials' self-reset: exactly there, so the table stays as it was
                    free = [back.copy()]
        return free[:4], touch, what

    def _on(self, tray: str) -> List[str]:
        """Items resting on the tray (inside its footprint, just above its top)."""
        it = next(i for i in self.r.scene.items if i.name == tray)
        c = self.r.d.body(tray).xpos
        yaw = self._yaw(tray)
        out = []
        for o in self.r.scene.items:
            p = self.r.d.body(o.name).xpos - c
            u = math.cos(yaw) * p[0] + math.sin(yaw) * p[1]
            v = -math.sin(yaw) * p[0] + math.cos(yaw) * p[1]
            if o.name != tray and abs(u) < it.dims[0] / 2 and abs(v) < it.dims[1] / 2 and 0.0 < p[2] < 0.3:
                out.append(o.name)
        return out

    @_receipt_on_error
    def place(self, obj, where, skill_id) -> Receipt:
        t0 = self.r.now()
        if self.held is None or self.held.item != obj.object_id:
            return self._rc("place", "refused", f"Not holding {obj.object_id}.", t0)
        lost = self._dropped_on_the_way()
        if lost:
            return lost
        spots, touch, what = self._surface_spots(where)
        if not spots:
            return self._rc("place", "failed", f"No free spot on {where} for {obj.object_id}. Still holding it.", t0,
                            stage="plan")
        return self._release_at("place", spots, skill_id, touch, what, where)

    def _dropped_on_the_way(self, tool: str = "place") -> Optional[Receipt]:
        """The held item isn't at the hand any more (it slipped out on a drive or a carry move): say so
        and where it is, instead of 'letting go' of nothing and calling the fall a tip."""
        h, r = self.held, self.r
        ee_name = self.P.arms[h.arm].end_effector
        if not getattr(r, "sees_truth", True):
            # the real robot: the mirror's item stays where it was seen (nothing carries it), so its
            # position says nothing. The fingers do: closed well past the item's width = it's gone.
            # Never open the hand here (robot day 12-05: this check, reading the mirror, opened the real
            # gripper and dropped a cube that was held fine).
            from roplay.embodiment import make_end_effector

            reading = float(make_end_effector(r, ee_name).width())  # the finger opening, m (command units -> width)
            if reading >= LOST_FRACTION * float(h.width):
                return None
            item = h.item
            self.held = None
            return self._rc(tool, "failed", f"{item} isn't in the hand any more: the fingers closed to "
                                            f"{reading * 1e3:.0f} mm on a {h.width * 1e3:.0f} mm item. Where it fell "
                                            f"needs a look.", self.r.now(), stage="carry",
                            data={"finger_reading_m": round(reading, 4), "holding": None})
        ik = self.gp.iks[h.arm]
        ik.sync(r.d.qpos)
        tcp, _ = ik.fk(frame="world")
        p = r.d.body(h.item).xpos.copy()
        if np.linalg.norm(p - tcp) < 0.5 * float(np.linalg.norm(h.extents)) + 0.08:
            return None
        item = h.item
        self.held = None
        from roplay.embodiment import make_end_effector

        make_end_effector(r, ee_name).open_to(min(RELEASE_OPEN_MAX_M, h.width + RELEASE_OPEN_MARGIN_M))
        where = "on the floor" if p[2] < 0.3 else f"at ({p[0]:.2f}, {p[1]:.2f})"
        return self._rc(tool, "failed", f"{item} isn't in the hand any more: it slipped out on the way and is "
                                        f"{where}. The hand is empty.", self.r.now(), stage="carry",
                        data={"item_final": [round(float(v), 3) for v in p], "holding": None})

    @_receipt_on_error
    def discard(self, obj) -> Receipt:
        t0 = self.r.now()
        if self.held is None or self.held.item != obj.object_id:
            return self._rc("discard", "refused", f"Not holding {obj.object_id}.", t0)
        absent = getattr(self.r.venue.bin, "absent", None)
        if absent:  # (EYE-39 / audit B2) no bin seen: its placeholder is never a drop target. Nothing moves, the hand
            # keeps the item, the arm stays in service; the brain says why
            return self._rc("discard", "refused", f"{bin_absent_line(obj.object_id)} I'm still holding it.", t0,
                            stage="plan", data={"bin_absent": absent, "holding": obj.object_id})
        lost = self._dropped_on_the_way("discard")
        if lost:
            return lost
        bx, by, _ = self.r.base_pose()
        near = math.hypot(self.r.venue.bin.pose.x - bx, self.r.venue.bin.pose.y - by) < BIN_REACH
        if self.at != "trash" and not near and self.gp.allow_base:  # stationary: try from here
            g = self.go_to("trash")
            if not g.ok:
                return self._rc("discard", g.status, g.say + f" Still holding {obj.object_id}.", t0, stage="drive")
        bin_ = self.r.venue.bin
        top = float(self.r.d.site("bin_opening").xpos[2])
        # over the side of the opening toward the holding arm's shoulder first (it's 35 cm wide; the
        # far side is a long reach)
        x, y, _ = self.r.base_pose()
        ik = self.gp.iks[self.held.arm]
        ik.sync(self.r.d.qpos)
        sx, sy = ik.cfg.get_transform_frame_to_world(ik.shoulder_body, "body").translation()[:2]
        to_robot = np.array([sx - bin_.pose.x, sy - bin_.pose.y])
        to_robot /= np.linalg.norm(to_robot)
        # how far toward the robot the item's centre can go and still drop inside the opening, in the
        # bin's own frame (a long bin pointing away lets the drop come much closer than its short side)
        margin = 0.5 * float(np.hypot(*self.held.extents[:2])) + 0.015
        # a tub: over its bottom (inside the walls), so the item lands on the floor, not on a sloping wall
        foot = bin_.size[:2] if getattr(bin_, "bottom", None) is None else \
            [v - 2 * bin_.wall for v in bin_.bottom]
        hx, hy = foot[0] / 2 - margin, foot[1] / 2 - margin
        cb, sb = math.cos(bin_.pose.yaw), math.sin(bin_.pose.yaw)
        du, dv = cb * to_robot[0] + sb * to_robot[1], -sb * to_robot[0] + cb * to_robot[1]
        lims = [h / abs(c) for h, c in ((hx, du), (hy, dv)) if abs(c) > 1e-6]
        inner = max(0.0, min(lims)) if lims and hx > 0 and hy > 0 else 0.0
        spots = [np.array([bin_.pose.x + k * to_robot[0], bin_.pose.y + k * to_robot[1], top])
                 for k in (inner, inner / 2, 0.0)]
        # (what a session dropped earlier -- RehearsedSkills._with_binned, "binned_*" -- counts where it was let go,
        # as the real arm's mirror has it: settled by the rehearsal's physics it ranked the spots differently and
        # the real drop's pinned spot wasn't the rehearsed one, twin 12-06)
        inside = [np.asarray(i.pos[:2], float) if i.name.startswith("binned_") else self.r.d.body(i.name).xpos[:2].copy()
                  for i in self.r.scene.items if i.name != self.held.item and self.in_bin(i.name)]
        if inside:  # something's in there already: drop where it isn't, so the item lands on the bottom.
            # Spots across the whole opening (a 3 x 3 grid in the bin's frame), clear of what's in
            # there, nearest the robot first (the planner ranks them its own way, so filter, not sort)
            grid = [np.array([bin_.pose.x + cb * u - sb * v, bin_.pose.y + sb * u + cb * v, top])
                    for u in np.linspace(-hx, hx, 3) for v in np.linspace(-hy, hy, 3)] if hx > 0 and hy > 0 else []
            clear = [sp for sp in spots + grid if min(np.hypot(*(sp[:2] - q)) for q in inside) > margin + BIN_ITEM_GAP]
            clear.sort(key=lambda sp: np.hypot(sp[0] - x, sp[1] - y))
            spots = clear[:5] or spots
        # low first: the same spots just above the bin's floor (the release puts the item's bottom the skill's low_z
        # higher still: ~15 mm), so it is set down, not dropped the bin's depth (12-12: let go at the rim, items fell
        # ~12 cm into a 113 mm bin); the planner and the rehearsal gate keep the hand its usual gap from the walls,
        # and where it can't get down there the spots at the opening follow, as before
        deep = []
        if bin_low_on() and self.bin_low:
            floor = float(self.r.d.body("bin").xpos[2]) + float(getattr(bin_, "wall", 0.0) or 0.0)
            low = floor + BIN_LOW_ABOVE_FLOOR_M
            # inside the bin the open hand, not just the item, must keep the gate's gap from the walls: only spots
            # (or else the bin's middle) that far in from the floor's edges on both axes (the fingers may open either
            # way), whatever the item's own margin allowed
            from roplay.sim.gate import REHEARSE_GAP

            hand = 0.5 * min(RELEASE_OPEN_MAX_M, self.held.width + RELEASE_OPEN_MARGIN_M) + BIN_LOW_FINGER_M
            need = max(margin, hand) + REHEARSE_GAP + BIN_LOW_SLACK_M
            fx, fy = foot[0] / 2 - need, foot[1] / 2 - need

            def inside_by(sp) -> bool:
                du_, dv_ = sp[0] - bin_.pose.x, sp[1] - bin_.pose.y
                return abs(cb * du_ + sb * dv_) <= fx and abs(-sb * du_ + cb * dv_) <= fy

            xy = [sp for sp in spots if inside_by(sp)] if fx >= 0 and fy >= 0 else []
            mid = np.array([bin_.pose.x, bin_.pose.y, top])
            if not xy and fx >= 0 and fy >= 0 and not inside:
                xy = [mid]
            if inside and fx >= 0 and fy >= 0 and top - low > 0.02:
                # something's in there already (12-15 session: the clear spots at the opening -- a grid at the
                # item's own margin from the walls -- all lay outside the band the hand fits low, and the one spot
                # in it, the middle, was next to the first item: every later item fell the bin's depth). Spots
                # across that band instead, each level clear of what stands there: on the floor every binned item
                # counts with its own footprint; half way up only one standing up to that height (the hand comes
                # down over a lower one). The planner and the rehearsal gate still check the hand and the item
                # against all of it
                deep = [(tag, self._bin_deep_spots(bin_, fx, fy, z, margin, (x, y))) for tag, z in
                        (("low", low), ("mid", 0.5 * (low + top)))]
                deep = [(tag, sps) for tag, sps in deep if sps]
                xy = []
            if top - low > 0.02 and xy:  # just above the floor, then half way up (where the hand can't get that deep)
                deep = [("low", [np.array([sp[0], sp[1], low]) for sp in xy]),
                        ("mid", [np.array([sp[0], sp[1], 0.5 * (low + top)]) for sp in xy])]
        return self._release_at("discard", spots, "drop_in_bin", ("bin",), "the bin", "bin", deep=deep)

    @_receipt_on_error
    def hand_over(self, skill_id, _avoid: Tuple[str, ...] = (), _left: Optional[float] = None,
                  _from=None) -> Receipt:
        """`_avoid`: grip families not to use (a retry after a reach that didn't get to the rim).
        `_left` / `_from`: a follow-up push for what a short one left (how far still to go; the tray's
        start point and push direction), planned afresh from where the tray now is."""
        from roplay.motion.grab import grab

        t0, r = self.r.now(), self.r
        if self.at not in self.r.venue.stations:  # stopped between stations (a blocked drive)
            return self._rc("hand_over", "failed", "Not at a station: go_to the counter first.", t0, stage="plan")
        tray = next((o for o in self.perceive(self.at) if o.label == "tray"), None)
        if tray is None:
            return self._rc("hand_over", "failed", "No tray here.", t0, stage="plan")
        skill = self.lib[skill_id]
        if _left is not None:  # the same push, only as long as what's left
            skill = skill.model_copy(deep=True)
            for c in (c for st in skill.stages for c in st.constraints if c.kind == "follow" and c.path):
                end = c.path[-1]
                end.pos = [_left] + list(end.pos[1:])
        bp = r.base_pose()
        p0 = r.d.body(tray.object_id).xpos.copy()
        riders0 = {n: r.d.body(n).xpos.copy() for n in self._on(tray.object_id)}
        riding = tuple(self._on(tray.object_id))
        table = f"table_{self.r.venue.stations[self.at].table}"
        plan = self.gp.plan(r.d.qpos.copy(), tray.object_id, np.array(tray.pose[:3]), 0.0, 0.0, tray.pose[3], bp,
                            r.venue, arm_q=self._arm_q(), skill=skill, extents=tray.extents, ride=riding,
                            near=(table,), avoid=_avoid)
        data = {"skill": skill_id, "plan_tried": plan.tried, **({"avoided": list(_avoid)} if _avoid else {})}
        if not plan.ok:
            why = plan.notes[-1] if plan.notes else "no push found"
            return self._rc("hand_over", "failed", f"Can't reach the tray's edge ({why}).", t0, stage="plan", data=data)
        dur = skill.stages[1].constraints[0].path[-1].t if len(skill.stages) > 1 and skill.stages[1].constraints else 2.0
        base_z = float(r.d.body(self.P.base_frame).xpos[2])
        ik = self.gp.iks[plan.stance.arm]
        # once the fingers close, the tray moves with them and the riders with the tray (the IK's model of
        # them stays put): only from then on may the hand pass where they are now. Before that -- the
        # reach and approach -- the arm must keep clear of them like anything else.
        extra = riding + (tray.object_id,)

        def on_stage(st):
            self._doing(f"hand_over:{st}")
            if st == "close":
                ik.held = tuple(ik.held) + extra
        try:
            out = grab(r, self.gp.iks, plan.stance, plan.option, plan.check, bp, base_z, plan.option.width or 0.0,
                       item=(tray.object_id, table),
                       gripper_open_m=plan.grip_width, sync=lambda: r.d.qpos, speed=max(0.06, 0.25 / dur),
                       on_stage=on_stage,
                       recheck=lambda moved: self.gp.recheck(r.d.qpos.copy(), plan.stance, plan.option, bp, moved,
                                                             plan.touch, plan.grip_width, ride=riding))
        except Interrupted as e:  # let go of the rim where it is
            from roplay.embodiment import make_end_effector

            make_end_effector(r, self.P.arms[plan.stance.arm].end_effector).open_to(plan.grip_width)
            r.advance(0.4)
            return self._stopped("hand_over", e, t0, "sliding the tray", data)
        finally:
            ik.held = tuple(h for h in ik.held if h not in extra)
        self.activity = ""
        if out.get("aborted"):
            # the fast reach ended off the rim (another arm shape; a stance with a base shift isn't
            # dry-run by the planner), the fingers never closed. Bring the hand in and plan again from
            # here without that grip: the base has made its shift, so the planner's dry run now applies.
            from roplay.motion.grip_log import grip_key

            self._retreat(plan.stance.arm, (tray.object_id, table) + riding)
            if not _avoid:
                return self.hand_over(skill_id, _avoid=(grip_key(plan.option.name),), _left=_left, _from=_from)
            data.update(grip=plan.option.name, tcp_err_m={k: round(v, 4) for k, v in out.items() if k != "holding"})
            return self._rc("hand_over", "failed", f"Couldn't reach the tray's rim ({out.get('reach', 0) * 1e3:.0f} mm "
                                                   f"off); the tray didn't move.", t0, stage="reach", data=data)
        # release + retreat (the skill's last stages): open, then straight up
        from roplay.embodiment import make_end_effector
        from roplay.motion.cartesian import move_tcp

        make_end_effector(r, self.P.arms[plan.stance.arm].end_effector).open_to(plan.grip_width)
        r.advance(0.5)
        ik = self.gp.iks[plan.stance.arm]
        ik.sync(r.d.qpos)
        ik.set_joints(dict(zip(ik.joints, r.commanded_positions(ik.joints), strict=True)))
        p_tcp, q_tcp = ik.fk(frame="world")
        move_tcp(r, ik, p_tcp + np.array([0.0, 0.0, RETREAT_UP]), q_tcp, frame="world", sync_qpos=r.d.qpos,
                 ignore=(tray.object_id, table))
        r.advance(0.5)
        moved = r.d.body(tray.object_id).xpos - p0
        push = np.array(plan.option.waypoints[2].pos) - np.array(plan.option.waypoints[1].pos)
        along = float(np.dot(moved[:2], push[:2] / max(1e-9, np.linalg.norm(push[:2]))))
        data.update(grip=plan.option.name, slid_m=round(along, 3), tcp_err_m={k: round(v, 4) for k, v in out.items()
                                                                               if k != "holding"})
        still_on = set(self._on(tray.object_id))
        data["riders_kept"] = sorted(n for n in riders0 if n in still_on)
        data["riders_lost"] = sorted(n for n in riders0 if n not in still_on)
        if data["riders_lost"]:
            return self._rc("hand_over", "failed", f"The tray moved but {', '.join(data['riders_lost'])} fell off.", t0,
                            stage="slide", data=data)
        full = float(np.linalg.norm(push[:2]))
        if _from is None:
            _from = (p0[:2].copy(), push[:2] / max(1e-9, full), full)
        start, u, want = _from
        total = float(np.dot(r.d.body(tray.object_id).xpos[:2] - start, u))  # all pushes so far
        data["slid_total_m"] = round(total, 3)
        if total < 0.6 * want:
            # a short push (the hand ran out of reach or slipped on the rim): once more for what's left,
            # from where the tray is now -- the planner may step the base in
            if _left is None and want - total > 0.03:
                again = self.hand_over(skill_id, _left=want - total, _from=_from)
                if again.ok:
                    return again
                data["follow_up"] = {"say": again.say, "stage": again.stage,
                                     **{k: v for k, v in again.data.items() if k != "plan_tried"}}
            return self._rc("hand_over", "failed", f"The tray only moved {total * 100:.0f} cm.", t0, stage="push",
                            data=data)
        return self._rc("hand_over", "done", "Tray slid to the customer.", t0, data=data)
