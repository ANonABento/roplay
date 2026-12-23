"""The tools' backend in the twin: go_to / look / pick (place, discard, hand_over next) on a
SimRobot, each returning a receipt.

Perception here is the twin's truth (`look` reads item poses from the scene) behind the same
PerceivedObject contract the camera pipeline fills in Phase 4. Everything else is the real
stack: navigation + LiDAR docking, the skill library, the grab planner, the staged grab.

The file was split on 12-21 (no behaviour change). SimSkills is assembled here from its parts, each a mixin in a
sibling module; every name this module had is still importable from it:
  skills_common     constants, Held, LiftSlip, small helpers
  skills_go_look    go_to, look / perceive, the carry before a drive
  skills_pick       pick, the grip log
  skills_release    _release_at (place and discard end there), its checks
  skills_transport  the lift / carry / lower as one motion, the lift's slip check
  skills_replay     replaying rehearsed segments
  skills_retreat    the empty hand's way back
  skills_drop       place, discard and their spots
  skills_hand_over  hand_over
New code goes in the part it belongs to (or a new one), not here.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.robot.interface import Interrupted, PathBlocked
from roplay.skills import load_library
from roplay.skills.adapt import retrieve
from roplay.storage.schemas import PerceivedObject, Receipt
from roplay.sim.skills_common import (
    AFTER_RETREAT_FAST_S, AFTER_RETREAT_S, BIN_DEEP_SPOTS, BIN_ITEM_GAP, BIN_LOW_ABOVE_FLOOR_M, BIN_LOW_FINGER_M,
    BIN_LOW_SLACK_M, BIN_REACH, BIN_TIP, BIN_TIP_FAR, CARRY_DIP, CARRY_MIN_Z, CARRY_SPEED, CARRY_SPOTS, CARRY_TILT,
    CARRY_TURNS, CARRY_XY, FAST_WAITS_ENV, FINGER_BELOW_TCP, GRASP_TOL, HELD_TURNS, LIFT_EMPTY_SHARE, LIFT_MIN_M,
    LIFT_SHARE, LOST_FRACTION, RELEASE_OPEN_MARGIN_M, RELEASE_OPEN_MAX_M, RELEASE_WAIT_FAST_S, RELEASE_WAIT_S,
    REPLAY_HOLD_MAX_S, REPLAY_START_TOL, RETREAT_FRACS, RETREAT_UP, RIDE_LEAN_MIN, RIDE_SLACK, RIDE_STEPS, SHAPES,
    SQUARE_TOL, WIDE_MARGIN_M, Held, LiftSlip, _corner_dip, _ease, _receipt_on_error, bin_absent_line, bin_low_on,
    drop_waits, fast_waits_on,
)
from roplay.sim.skills_drop import DropSkills
from roplay.sim.skills_go_look import GoLookSkills
from roplay.sim.skills_hand_over import HandOverSkills
from roplay.sim.skills_pick import PickSkills
from roplay.sim.skills_release import ReleaseSkills
from roplay.sim.skills_replay import ReplaySkills
from roplay.sim.skills_retreat import RetreatSkills
from roplay.sim.skills_transport import TransportSkills

__all__ = [
    "SimSkills", "stop_view", "Interrupted", "PathBlocked", "PerceivedObject", "Receipt", "load_library",
    "retrieve", "AFTER_RETREAT_FAST_S", "AFTER_RETREAT_S", "BIN_DEEP_SPOTS", "BIN_ITEM_GAP",
    "BIN_LOW_ABOVE_FLOOR_M", "BIN_LOW_FINGER_M", "BIN_LOW_SLACK_M", "BIN_REACH", "BIN_TIP", "BIN_TIP_FAR",
    "CARRY_DIP", "CARRY_MIN_Z", "CARRY_SPEED", "CARRY_SPOTS", "CARRY_TILT", "CARRY_TURNS", "CARRY_XY",
    "FAST_WAITS_ENV", "FINGER_BELOW_TCP", "GRASP_TOL", "HELD_TURNS", "LIFT_EMPTY_SHARE", "LIFT_MIN_M", "LIFT_SHARE",
    "LOST_FRACTION", "RELEASE_OPEN_MARGIN_M", "RELEASE_OPEN_MAX_M", "RELEASE_WAIT_FAST_S", "RELEASE_WAIT_S",
    "REPLAY_HOLD_MAX_S", "REPLAY_START_TOL", "RETREAT_FRACS", "RETREAT_UP", "RIDE_LEAN_MIN", "RIDE_SLACK",
    "RIDE_STEPS", "SHAPES", "SQUARE_TOL", "WIDE_MARGIN_M", "Held", "LiftSlip", "_corner_dip", "_ease",
    "_receipt_on_error", "bin_absent_line", "bin_low_on", "drop_waits", "fast_waits_on",
]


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


class SimSkills(GoLookSkills, PickSkills, ReleaseSkills, TransportSkills, ReplaySkills, RetreatSkills, DropSkills, HandOverSkills):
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

    def _doing(self, what: str) -> None:
        self.activity = what
        self.r._record("activity", what=what)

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

    def now(self) -> float:
        return self.r.now()

    def wait(self, dt: float) -> None:
        """Let time pass, everything held (waiting for the customer)."""
        if dt > 0:
            self.r.advance(dt)

    def _rc(self, tool, status, say, t0, **kw) -> Receipt:
        return Receipt(tool=tool, status=status, say=say, t_start=t0, t_end=self.r.now(), **kw)

    def _torso_q(self) -> Dict[str, float]:
        """The torso joints as they are now (the planner starts from these; a fixed torso keeps them)."""
        names = list(self.P.groups.get("body", []))
        return dict(zip(names, self.r.joint_positions(names), strict=True)) if names else {}

    def _arm_q(self) -> Dict[str, float]:
        return {j: v for a in self.P.arms for j, v in zip(self.P.arms[a].joints,
                                                          self.r.joint_positions(self.P.arms[a].joints), strict=True)}

    # --- character -------------------------------------------------------------------
    def say(self, text: str) -> Receipt:
        t0 = self.r.now()
        self.r.say(text)
        return self._rc("say", "done", "Said it.", t0)

    def act(self, clip: str) -> Receipt:
        t0 = self.r.now()
        self.r._record("act", clip=clip)
        return self._rc("act", "done", f"Played {clip}.", t0)

    def _base_frame(self, p_world: np.ndarray) -> np.ndarray:
        x, y, yaw = self.r.base_pose()
        c, s_ = math.cos(yaw), math.sin(yaw)
        base_z = float(self.r.d.body(self.P.base_frame).xpos[2])
        return np.array([c * (p_world[0] - x) + s_ * (p_world[1] - y), -s_ * (p_world[0] - x) + c * (p_world[1] - y),
                         p_world[2] - base_z])
