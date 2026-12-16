"""The human-like drive posture: stand the torso up and tuck the arms to the chest before the base moves, crouch back
to the working stance after it arrives (user 12-15: "elbows tucked back, arms near the chest, more like a human; at a
table it's hard to move the arms back up from the hips pose").

    ROPLAY_DRIVE_POSTURE=1                   # off by default: today's hips carry in the crouch stays the default
    dp = attach(driver, robot)               # real_nav's driver + the RealG2 (or a SimRobot in the twin)
    before_drive(driver)                     # real_nav.preflight's one hook: stand up if not already (None = go)
    after_job(driver)                        # the nav lane, once a job ends: crouch back to the working stance
    python -m roplay.runtime.navigation.drive_posture rehearse|stand|crouch [--real]   # runbook row P1

**The two stances.**
- *Drive*: the torso upright (every body joint at 0, clamped into its safe range: `reach.reference_torso`) and the arms
  in the "chest" carry (`posture.CARRY_STYLES["chest"]`, solved upright: hands by the lower chest, forearms near level,
  elbows back; reach 0.39 m, inside the 0.40 m footprint). Head joints are never touched.
- *Work*: the crouch the robot rests and works at tables in (its body joints as read before standing up; the 11-30
  snapshot's -0.69 / 1.57 / -0.87 when nothing was read), arms as they were before standing up, or -- after a drive --
  the chest carry kept as it is: at a table the hands are then already above its top and unfold upward-free. In the
  crouch the chest carry's forearms reach 0.46 m (the crouch moves the shoulders ~7 cm forward): fine standing still,
  and the next drive stands up first anyway.

**One joint-space plan, checked before it runs** (`plan`): the straight joint move, else one via pose on a small grid
(the arms and the torso each a share of their way; arms leading first). Sampled every CHECK_STEP of the lead joint, each pose must keep
- every arm part >= GAP from the robot's own body and the other arm (the carry pose's own CARRY_SELF_GAP),
- every robot part that moves (arms, grippers, torso, head) >= GAP from the world (the RealG2 mirror's scene: on the
  robot, the table the session measured; the twin also rehearses the worst case, the demo table at its dock distance),
- the arms' planar reach never wider than the wider of its two stances or the footprint + OVERHANG_OK (the move never
  sweeps the arms out past where the stances themselves put them; the crouched chest carry's 0.46 m is such a stance).
**Timing**: `timing.stream` (the one place every arm move is timed, under every robot cap), with each segment's lead-joint
speed held so the torso joints stay under TORSO_VEL / TORSO_ACC (the maker's own gestures' typical top waist speed,
docs/research/vendor_envelope_1212.md §1: natural, not a dance) and the arms under the profile's "transit" class (user
12-08: "human speed or faster"), times `scale` (FIRST_SCALE until the robot row P1 passes).

**Never with the wheels moving.** `before_drive` runs in real_nav's preflight, before the drive owns the gate and before
any wheel command; it refuses (and the drive with it) unless real_nav has no mode running and the map pose's speed is
under real_nav.STILL_SPEED, and checks the speed again after the move. While a posture move streams, `moving` is True:
the nav lane's arm guard (`RealG2.base_busy`) lets exactly that move through and nothing else.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.posture import CARRY_SELF_GAP, ROBOT_PREFIXES, arm_reach, carry_pose, footprint_radius

log = logging.getLogger("roplay.nav")

FLAG_ENV = "ROPLAY_DRIVE_POSTURE"  # "1": stand up + chest carry before a drive, crouch back after (default off)
SCALE_ENV = "ROPLAY_DRIVE_POSTURE_SCALE"  # share of the natural speeds below (default FIRST_SCALE)
DRIVE_STYLE = "chest"  # posture.CARRY_STYLES: the human-like carry (user 12-15)
GAP = CARRY_SELF_GAP  # m every arm part keeps from the body / other arm, and every moving part from the world
TORSO_VEL = 0.41  # rad/s per torso joint: the maker's factory gestures' p95 waist peak (vendor_envelope_1212 §1;
#                   their top is 0.53, the planning limit 1.21: we stay with what the maker's gestures look like)
TORSO_ACC = 0.87  # rad/s^2 per torso joint: the same gestures' p95 waist acceleration (vendor_envelope_1212 §1)
ARM_CLASS = "transit"  # the profile's speed class for the arms (1.5 rad/s, 2.0 rad/s^2: user 12-08, human speed)
FIRST_SCALE = 0.5  # the first robot runs at half speed (as carry_pose_test.FRAC_VMAX) until runbook row P1 passes
VIA_SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)  # the via pose's grid: how far each group has moved (20 candidates)
STOP_CHECK_STEP = 0.1  # rad of lead-joint travel between stop-word checks (<= 0.25 s at the torso's natural speed)
CHECK_STEP = 0.03  # rad of lead-joint travel between checked poses (a 0.7 m arm sweeps <= 2 cm per sample)
AT_TOL = 0.05  # rad per joint: already in a stance (carry_pose_test.BACK_TOL_RAD)
GAP_NOISE = 0.002  # m: a gap may wobble this much between samples while leaving / arriving (box corners vs a curve)
LOOK = 0.30  # m: pairs further apart than this (bounding spheres) are not measured (far above GAP)
ARM_PREFIXES_SELF_SKIP = ("link1", "link2")  # an arm's shoulder links sit on the torso (as ArmIK._pairs skips them)
# The working crouch the robot rests and works in when nothing better was read: the 11-30 snapshot
# (data/robot/snap_1130/pose_tf.json; the robot read -0.69 / 1.56 / -0.86 again on 12-15).
CROUCH_SNAPSHOT = "data/robot/snap_1130/pose_tf.json"

DRIVE, WORK, OTHER = "drive", "work", "other"


def enabled(env=None) -> bool:
    e = os.environ if env is None else env
    return e.get(FLAG_ENV, "").strip().lower() in ("1", "true", "on", "yes")


def speed_scale(env=None) -> float:
    e = os.environ if env is None else env
    s = float(e.get(SCALE_ENV) or FIRST_SCALE)
    if not 0.0 < s <= 1.0:
        raise ValueError(f"{SCALE_ENV}={s}: a share of the natural speeds in (0, 1]")
    return s


# --- the stances ---------------------------------------------------------------------------------------------------
def body_joints(profile) -> List[str]:
    return list(profile.groups.get("body", []))


def arm_joints(profile) -> List[str]:
    return [j for a in profile.arms.values() for j in a.joints]


def upright(profile) -> Dict[str, float]:
    """The torso upright: every body joint at 0, clamped into its safe range."""
    from roplay.motion.reach import reference_torso

    return {j: v for j, v in reference_torso(profile).items() if j in body_joints(profile)}


def snapshot_crouch(profile) -> Dict[str, float]:
    from pathlib import Path

    p = Path(__file__).resolve().parents[3] / CROUCH_SNAPSHOT
    j = json.loads(p.read_text())["joints"]
    return {n: float(j[n]) for n in body_joints(profile)}


def drive_stance(profile) -> Dict[str, float]:
    """Torso upright + the chest carry (solved upright: posture.solve_carry)."""
    c = carry_pose(profile, DRIVE_STYLE)
    if c.notes:
        raise RuntimeError(f"no {DRIVE_STYLE} carry pose: {'; '.join(c.notes)}")
    return {**upright(profile), **c.q}


def near(q: Mapping[str, float], want: Mapping[str, float], tol: float = AT_TOL) -> bool:
    return all(abs(q[j] - v) <= tol for j, v in want.items())


# --- clearance -----------------------------------------------------------------------------------------------------
@dataclass
class GeomSets:
    moving: np.ndarray  # robot parts that move here (arms, grippers, torso, head)
    world: np.ndarray  # everything solid that isn't the robot (not the floor)
    arms: Dict[str, np.ndarray]  # each arm's parts (shoulder links left out)
    robot_not: Dict[str, np.ndarray]  # per arm: the robot's parts that aren't that arm


_SETS: Dict[int, Tuple[object, GeomSets]] = {}


def geom_sets(m) -> GeomSets:
    import mujoco

    key = id(m)
    if key in _SETS and _SETS[key][0] is m:
        return _SETS[key][1]  # type: ignore[return-value]
    solid = [g for g in range(m.ngeom)
             if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
    name = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
    robot = [g for g in solid if name(g).startswith(ROBOT_PREFIXES)]
    world = [g for g in solid if not name(g).startswith(ROBOT_PREFIXES)]
    moving = [g for g in robot if name(g).startswith(("arm_", "gripper_", "body_", "head_"))]
    arms, rest = {}, {}
    for s in ("l", "r"):
        own = (f"arm_{s}_", f"gripper_{s}_")
        arms[s] = np.array([g for g in robot if name(g).startswith(own)
                            and not name(g).endswith(ARM_PREFIXES_SELF_SKIP)], int)
        rest[s] = np.array([g for g in robot if not name(g).startswith(own)], int)
    sets = GeomSets(np.array(moving, int), np.array(world, int), arms, rest)
    _SETS[key] = (m, sets)
    return sets


def _gap(m, d, a: np.ndarray, b: np.ndarray, look: float = LOOK) -> Tuple[float, Optional[str]]:
    """Smallest distance between geom sets a and b (bounding spheres first: only pairs that could be close)."""
    import mujoco

    if not len(a) or not len(b):
        return look, None
    near_ = (np.linalg.norm(d.geom_xpos[a][:, None, :] - d.geom_xpos[b][None, :, :], axis=2)
             - m.geom_rbound[a][:, None] - m.geom_rbound[b][None, :]) < look
    best, what, ft = look, None, np.zeros(6)
    for i, j in zip(*np.nonzero(near_)):
        dist = mujoco.mj_geomDistance(m, d, int(a[i]), int(b[j]), look, ft)
        if dist < best:
            best, what = dist, f"{m.body(m.geom_bodyid[a[i]]).name}|{m.body(m.geom_bodyid[b[j]]).name}"
    return float(best), what


def world_close(gaps: Sequence[float], gap: float) -> Optional[float]:
    """The world gap along a path is fine when every sample keeps `gap`, except at its two ends: a stance that is
    itself closer (a hand resting by an item on the table) may only move away until it is clear, and the last
    stretch into such a stance may only close in. Returns the offending gap (None: fine)."""
    g = np.asarray(gaps, float)
    clear = np.nonzero(g >= gap)[0]
    if not len(clear):  # never clear: fine only if it never gets closer than both its ends
        lo = min(g[0], g[-1])
        return None if g.min() >= lo - GAP_NOISE else float(g.min())
    a, b = int(clear[0]), int(clear[-1])
    head, mid, tail = g[: a + 1], g[a: b + 1], g[b:]
    if len(head) > 1 and np.any(np.diff(head) < -GAP_NOISE):  # leaving: never closer than it was
        return float(head.min())
    if len(tail) > 1 and np.any(np.diff(tail) > GAP_NOISE):  # arriving: only closing in
        return float(tail.min())
    return None if mid.min() >= gap else float(mid.min())


@dataclass
class PathCheck:
    ok: bool
    self_gap: float  # m, least arm-to-own-body / other-arm distance on the way
    world_gap: float  # m, least moving-part-to-world distance on the way
    reach_start: float  # m, the arms' planar reach at the start
    reach_max: float  # m, the widest on the way
    reach_end: float
    reach_limit: float  # m: the widest allowed (max(start, end, footprint + OVERHANG_OK))
    samples: int
    why: Optional[str] = None
    closest: Optional[str] = None


def check_path(m, profile, qpos: np.ndarray, waypoints: Sequence[Mapping[str, float]], gap: float = GAP) -> PathCheck:
    """Every pose along the straight joint segments between waypoints (CHECK_STEP of the lead joint apart):
    the self gap, the world gap and the arms' reach (module doc)."""
    import mujoco

    from roplay.runtime.navigation.trip import OVERHANG_OK

    sets = geom_sets(m)
    names = list(waypoints[-1])
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    adr = np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
    self_gap = LOOK
    closest = None
    worlds: List[float] = []
    reaches: List[float] = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        qa = np.array([a.get(k, b[k]) for k in names])
        qb = np.array([b[k] for k in names])
        steps = max(2, int(math.ceil(float(np.abs(qb - qa).max()) / CHECK_STEP)) + 1)
        for f in np.linspace(0.0, 1.0, steps):
            d.qpos[adr] = qa + f * (qb - qa)
            mujoco.mj_kinematics(m, d)
            g, what = _gap(m, d, sets.moving, sets.world)
            worlds.append(g)
            if g < gap and (closest is None or g <= min(worlds)):
                closest = what
            for s, mine in sets.arms.items():
                g, what = _gap(m, d, mine, sets.robot_not[s])
                if g < self_gap:
                    self_gap = g
                    if g < gap:
                        closest = what
            reaches.append(arm_reach(m, profile, d.qpos))
    world_gap = min(worlds)
    limit = max(reaches[0], reaches[-1], footprint_radius(profile) + OVERHANG_OK)
    why = None
    if self_gap < gap:
        why = f"an arm comes within {self_gap * 100:.1f} cm of the body (< {gap * 100:.0f})"
    elif (bad := world_close(worlds, gap)) is not None:
        why = f"comes within {bad * 100:.1f} cm of the surroundings (< {gap * 100:.0f}) on the way"
    elif max(reaches) > limit + 1e-3:
        why = f"the arms sweep out to {max(reaches):.2f} m (> {limit:.2f})"
    return PathCheck(why is None, round(self_gap, 4), round(world_gap, 4), round(reaches[0], 3), round(max(reaches), 3),
                     round(reaches[-1], 3), round(limit, 3), len(worlds), why, closest)


@dataclass
class Plan:
    ok: bool
    waypoints: List[Dict[str, float]]  # start first; every waypoint names the same joints
    kind: str  # "straight" / "via torso x% / arms y%"
    check: Optional[PathCheck]
    tried: List[Tuple[str, Optional[str]]] = field(default_factory=list)  # (kind, why it failed)

    @property
    def why(self) -> Optional[str]:
        return None if self.ok else "; ".join(f"{k}: {w}" for k, w in self.tried) or "no plan"


def plan(m, profile, qpos: np.ndarray, q_from: Mapping[str, float], q_to: Mapping[str, float]) -> Plan:
    """The first candidate joint path from q_from to q_to (body + arm joints) that passes check_path: the straight
    move, then one via pose with the arms one of VIA_SHARES of their way and the torso another, nearest the straight
    move first (at the demo table the torso leads: standing up lifts the hand off the item beside it)."""
    body = [j for j in body_joints(profile) if j in q_to]
    arms = [j for j in arm_joints(profile) if j in q_to]
    a = {j: float(q_from[j]) for j in q_to}
    b = {j: float(q_to[j]) for j in q_to}

    def via(fb: float, fa: float) -> Dict[str, float]:
        return {**{j: a[j] + fb * (b[j] - a[j]) for j in body}, **{j: a[j] + fa * (b[j] - a[j]) for j in arms}}
    grid = [(fb, fa) for fb in VIA_SHARES for fa in VIA_SHARES if fb != fa]
    grid.sort(key=lambda f: (abs(f[1] - f[0]), f[0] > f[1], -f[1]))  # nearest the diagonal; arms leading, then torso
    cands = [("straight", [a, b])] + [(f"via torso {fb:.0%} / arms {fa:.0%}", [a, via(fb, fa), b]) for fb, fa in grid]
    tried: List[Tuple[str, Optional[str]]] = []
    for kind, wps in cands:
        c = check_path(m, profile, qpos, wps)
        if c.ok:
            return Plan(True, wps, kind, c, tried)
        tried.append((kind, c.why))
    return Plan(False, [a, b], "none", None, tried)


# --- timing ----------------------------------------------------------------------------------------------------------
def segment_speeds(profile, waypoints: Sequence[Mapping[str, float]], scale: float, arm_vel: float, arm_acc: float
                   ) -> Tuple[List[float], float]:
    """(lead-joint speed cap per segment, one acceleration for the move) that keep every torso joint under
    TORSO_VEL / TORSO_ACC and every arm joint under arm_vel / arm_acc, all x scale (acc x scale^2). On a straight
    joint segment each joint moves in proportion to the lead joint, so joint j's speed is |dq_j| / |dq_lead| x the
    lead's."""
    body = set(body_joints(profile))
    sd, acc = [], math.inf
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        dq = {j: abs(b[j] - a[j]) for j in b}
        lead = max(dq.values())
        if lead < 1e-9:
            sd.append(arm_vel * scale)
            continue
        v_lim, a_lim = math.inf, math.inf
        for j, x in dq.items():
            if x < 1e-9:
                continue
            v_j, a_j = (TORSO_VEL, TORSO_ACC) if j in body else (arm_vel, arm_acc)
            v_lim = min(v_lim, v_j * lead / x)
            a_lim = min(a_lim, a_j * lead / x)
        sd.append(v_lim * scale)
        acc = min(acc, a_lim * scale * scale)
    return sd, acc


def duration(profile, waypoints, scale: float) -> float:
    """A planning estimate (s) of the move at the NEAR cap (the robot's default): each segment trapezoidal at its
    caps (the stream's own jerk-limited timing is what runs, ~1.5x this; this is for the log and the runbook)."""
    from roplay.robot import speed_policy

    v_arm, a_arm = speed_policy.class_limits(profile, speed_policy.near_cap(profile))[ARM_CLASS]
    sd, acc = segment_speeds(profile, waypoints, scale, v_arm, a_arm)
    t = 0.0
    for (a, b), v in zip(zip(waypoints[:-1], waypoints[1:]), sd):
        lead = max(abs(b[j] - a[j]) for j in b)
        t += lead / v + v / acc if lead > v * v / acc else 2.0 * math.sqrt(lead / acc)
    return t


class Stopped(RuntimeError):
    """A stop word during a posture move: the joints hold where they are."""


def split(waypoints: Sequence[Mapping[str, float]], step: float) -> Tuple[List[Dict[str, float]], List[int]]:
    """The same straight segments with extra collinear waypoints every `step` rad of the lead joint (the geometry and
    timing.stream's timing are unchanged: it doesn't stop at waypoints); returns (waypoints, the index of each original
    waypoint in them)."""
    out: List[Dict[str, float]] = [dict(waypoints[0])]
    keep = [0]
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        n = max(1, int(math.ceil(max(abs(b[j] - a[j]) for j in b) / step)))
        for k in range(1, n + 1):
            out.append({j: a[j] + k / n * (b[j] - a[j]) for j in b})
        keep.append(len(out) - 1)
    return out, keep


def stream_plan(robot, p: Plan, scale: float, stop_asked: Callable[[], bool] = lambda: False) -> int:
    """Stream the plan on `robot` (SimRobot or RealG2) through timing.stream; returns the ticks sent. `stop_asked`
    is read every STOP_CHECK_STEP of the lead joint: True ends the move there (Stopped; the joints hold)."""
    from dataclasses import replace

    from roplay.motion import timing

    names = [n for n in p.waypoints[-1] if any(abs(w[n] - p.waypoints[0][n]) > 1e-9 for w in p.waypoints)]
    if not names:
        return 0
    lim = timing.limits_for(robot, cls=ARM_CLASS)
    v_arm, a_arm, _ = lim.of(ARM_CLASS)
    sd, acc = segment_speeds(robot.profile, p.waypoints, scale, v_arm, a_arm)
    lim = replace(lim, acc=min(lim.acc, acc), classes=tuple((n, v, min(a, acc), r) for n, v, a, r in lim.classes))
    wps, keep = split(p.waypoints, STOP_CHECK_STEP)
    seg = np.searchsorted(keep, np.arange(len(wps) - 1), side="right") - 1  # each fine segment's original segment
    Q = np.array([[w[n] for n in names] for w in wps], float)

    def check() -> None:
        if stop_asked():
            raise Stopped("stopped by request")
    marks = {i: check for i in range(1, len(wps) - 1)}
    return timing.stream(robot, names, Q, sd_max=[sd[k] for k in seg], lim=lim, classes=ARM_CLASS, marks=marks)


# --- on a robot ------------------------------------------------------------------------------------------------------
class DrivePosture:
    """Stand / crouch one robot (RealG2 or SimRobot). `base_still()`: why the base isn't standing still (None: it is)."""

    def __init__(self, robot, scale: Optional[float] = None, say_log: Callable[[str], None] = print):
        self.robot = robot
        self.profile = robot.profile
        self.scale = speed_scale() if scale is None else scale
        self.say_log = say_log
        self.moving = False  # a posture move is streaming (the lane's arm guard lets it through)
        self.work: Optional[Dict[str, float]] = None  # the working stance it stood up from
        self.last: Dict = {}  # the last move's record (plan, checks, times) for the runbook / console
        self.stop_asked: Callable[[], bool] = lambda: False  # the lane: a stop word for the running job
        self._lock = threading.Lock()

    def joints(self) -> Dict[str, float]:
        names = body_joints(self.profile) + arm_joints(self.profile)
        return dict(zip(names, self.robot.joint_positions(names), strict=True))

    def stance(self) -> str:
        q = self.joints()
        if near(q, drive_stance(self.profile)):
            return DRIVE
        if near(q, {j: v for j, v in snapshot_crouch(self.profile).items()}):
            return WORK
        return OTHER

    def at_drive(self) -> bool:
        return near(self.joints(), drive_stance(self.profile))

    def _qpos(self) -> np.ndarray:
        sync = getattr(self.robot, "sync", None)
        if callable(sync):
            sync()
        return self.robot.d.qpos.copy()

    def plan_to(self, target: Mapping[str, float]) -> Plan:
        return plan(self.robot.m, self.profile, self._qpos(), self.joints(), target)

    def stand(self, base_still: Callable[[], Optional[str]] = lambda: None) -> Optional[str]:
        """To the drive stance (no-op if there). Returns why not (None: done)."""
        if self.at_drive():
            return None
        now = self.joints()
        why = self._move(drive_stance(self.profile), base_still, "stand")
        if why is None:
            self.work = now
        return why

    def crouch(self, base_still: Callable[[], Optional[str]] = lambda: None, keep_arms: bool = True) -> Optional[str]:
        """To the working stance: the crouch it stood up from (else the snapshot's), arms kept in the carry
        (`keep_arms`, the default after a drive) or back where they were before standing up."""
        body = {j: v for j, v in (self.work or snapshot_crouch(self.profile)).items() if j in body_joints(self.profile)}
        arms = ({j: v for j, v in self.joints().items() if j in arm_joints(self.profile)} if keep_arms or not self.work
                else {j: self.work[j] for j in arm_joints(self.profile)})
        target = {**body, **arms}
        if near(self.joints(), target):
            return None
        return self._move(target, base_still, "crouch")

    def _move(self, target: Mapping[str, float], base_still: Callable[[], Optional[str]], what: str) -> Optional[str]:
        with self._lock:
            if why := base_still():
                return f"the base isn't still ({why}): the torso and arms move only with the wheels still"
            t0 = time.monotonic()
            p = self.plan_to(target)
            t_plan = time.monotonic() - t0
            self.last = {"what": what, "plan_ms": round(t_plan * 1e3, 1), "kind": p.kind, "ok": p.ok,
                         "tried": p.tried, "check": p.check.__dict__ if p.check else None,
                         "est_s": round(duration(self.profile, p.waypoints, self.scale), 2) if p.ok else None}
            if not p.ok:
                self.say_log(f"[posture] {what}: no clear path ({p.why})")
                return f"no clear {what} path: {p.why}"
            self.say_log(f"[posture] {what}: {p.kind}, ~{self.last['est_s']} s, self gap {p.check.self_gap * 100:.1f} cm,"
                         f" world gap {p.check.world_gap * 100:.1f} cm, reach {p.check.reach_end:.2f} m")
            self.moving = True
            t1 = time.monotonic()
            try:
                with _torso_on(self.robot):
                    self.last["ticks"] = stream_plan(self.robot, p, self.scale, self.stop_asked)
                self.last["stream_s"] = round(self.last["ticks"] / float(self.profile.control.joint_servo_rate_hz), 2)
            except Exception as e:  # noqa: BLE001 -- a stop or a refusal: the joints hold where they are
                self.last["error"] = f"{type(e).__name__}: {e}"
                return f"the {what} move stopped: {e}"
            finally:
                self.moving = False
                self.last["move_s"] = round(time.monotonic() - t1, 2)
            if why := base_still():  # (the wheels mustn't have moved meanwhile: say so loudly if they did)
                self.last["base_after"] = why
                return f"the base moved during the {what} move ({why})"
            return None


@contextlib.contextmanager
def _torso_on(robot):
    """RealG2 streams torso joints only with torso motion on (`RealG2.torso`): on for this move alone."""
    had = getattr(robot, "torso", None)
    if had is False:
        robot.torso = True
    try:
        yield
    finally:
        if had is False:
            robot.torso = False


# --- real_nav's hook and the lane's end -------------------------------------------------------------------------------
def attach(driver, robot, scale: Optional[float] = None, say_log: Callable[[str], None] = print) -> DrivePosture:
    """Give a real_nav driver its posture (the hook reads `driver.posture`)."""
    dp = DrivePosture(robot, scale, say_log)
    driver.posture = dp
    return dp


def wire_lane(driver, tools, robot=None) -> Optional[DrivePosture]:
    """The nav lane's side (with a posture attached): a stop word for the running job stops a posture move; once a job
    ends with the robot at its goal ("done"), it crouches back, still inside the job (the base job ends after it); and
    the arm guard (`robot.base_busy`, arms and wheels take turns) lets the posture move through, nothing else."""
    dp = getattr(driver, "posture", None)
    if dp is None:
        return None
    dp.stop_asked = lambda: (j := tools.current()) is not None and j.cancel.is_set()

    def end(name: str, result) -> None:
        if getattr(result, "status", "") == "done" and (why := after_job(driver)):
            tools.log.append(f"{name}: crouch: {why}")
    tools.on_end.append(end)
    if robot is not None:
        robot.base_busy = lambda: None if dp.moving else tools.job()
    return dp


def _base_still(driver) -> Callable[[], Optional[str]]:
    from roplay.runtime.navigation.real_nav import STILL_SPEED

    def why() -> Optional[str]:
        mode = getattr(driver, "mode", None)
        if mode is not None:
            return f"a {mode} drive is running"
        sp = driver.poses.speed()
        return None if sp < STILL_SPEED else f"moving at {sp:.2f} m/s"
    return why


def before_drive(driver) -> Optional[str]:
    """real_nav.preflight's hook: with ROPLAY_DRIVE_POSTURE=1 and a posture attached, stand up and tuck the arms to the
    chest before the drive (no-op when already there). Returns why the drive may not start (None: it may)."""
    dp = getattr(driver, "posture", None)
    if not enabled() or dp is None:
        return None
    if dp.at_drive():
        return None
    why = dp.stand(_base_still(driver))
    return f"drive posture: {why}" if why else None


def after_job(driver) -> Optional[str]:
    """The lane's end of a base job: crouch back to the working stance (arms kept tucked). None: done or nothing to do."""
    dp = getattr(driver, "posture", None)
    if not enabled() or dp is None:
        return None
    return dp.crouch(_base_still(driver))


# --- the runbook's row P1 and the twin rehearsal -----------------------------------------------------------------------
def rehearse(scene_meas, start: Mapping[str, float], scale: float = 1.0, hold_s: float = 1.0,
             frames: Optional[Callable] = None) -> Dict:
    """In a twin of the scene with the robot at `start`: stand (plan + stream), hold, crouch back (arms kept).
    Returns the record (plans, checks, twin contacts, how far each stance ended from its target)."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    r = SimRobot(scene=to_scene(scene_meas), start_joints=dict(start), sensor_noise=False)
    dp = DrivePosture(r, scale=scale, say_log=lambda s: None)
    hits: set = set()

    def watch(_t):
        hits.update(r.bumps())
        if frames is not None:
            frames(r)
        return None
    r.reflex = watch
    out: Dict = {"scale": scale}
    why = dp.stand()
    out["stand"] = {**dp.last, "why": why}
    target = drive_stance(r.profile)
    out["stand"]["end_off_rad"] = round(max(abs(dp.joints()[j] - v) for j, v in target.items()), 4)
    out["stand"]["reach_now"] = round(arm_reach(r.m, r.profile, r.d.qpos.copy()), 3)
    r.advance(hold_s)
    why = dp.crouch()
    out["crouch"] = {**dp.last, "why": why}
    out["crouch"]["end_off_rad"] = round(max(abs(dp.joints()[j] - v) for j, v in snapshot_crouch(r.profile).items()), 4)
    out["hits"] = sorted(hits)
    out["ok"] = bool(out["stand"]["why"] is None and out["crouch"]["why"] is None and not hits
                     and out["stand"]["end_off_rad"] < AT_TOL and out["crouch"]["end_off_rad"] < AT_TOL)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("rehearse", "stand", "crouch"))
    ap.add_argument("--real", action="store_true", help="on the Thor, after a passing rehearsal: move the robot (base "
                    "still, e-stop in hand)")
    ap.add_argument("--scene", default=None, help="a measured tabletop scene (default: open floor)")
    ap.add_argument("--scale", type=float, default=None, help=f"share of the natural speeds (default {FIRST_SCALE})")
    args = ap.parse_args(argv)
    from roplay.runtime.g2.carry_pose_test import DEMO_TABLE, _open_floor
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.tabletop import load

    meas = load(args.scene) if args.scene else _open_floor(load(DEMO_TABLE))
    scale = speed_scale() if args.scale is None else args.scale
    if not args.real:
        rec = rehearse(meas, _snapshot_joints(SNAPSHOT), scale=scale)
        print(json.dumps(rec, indent=1, default=str))
        return 0 if rec["ok"] else 1
    return _real(args.what, meas, scale)


def _real(what: str, meas, scale: float) -> int:
    """Runbook P1 on the Thor: the robot's joints now, rehearsed in the twin from there, then the same plan streamed
    through RealG2 (torso on for this move only; every servo safety check and the motion gate apply). The base never
    moves here: it is read before and after."""
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "g2"))
    from g2common import gdk  # noqa: E402  (the vendor GDK: only on the Thor)
    from real_g2 import RealG2  # noqa: E402

    from roplay.runtime.g2.pick_place import _receipt_line
    from roplay.sim.tabletop import to_scene

    with gdk() as g:
        robot = RealG2(g.Robot(), to_scene(meas), torso=False)
        dp = DrivePosture(robot, scale=scale)
        if (st := robot.gate.state()) is not None:
            print(f"[posture] the motion gate is closed ({st[0]}: {st[1]}): open it first", flush=True)
            return 1
        if what == "rehearse":
            p = dp.plan_to(drive_stance(robot.profile))
            print(f"[posture] stand plan from here: {p.kind if p.ok else 'NONE'} {p.check or p.why}", flush=True)
            return 0 if p.ok else 1
        why = dp.stand() if what == "stand" else dp.crouch()
        rec = robot.receipt()
        print(f"[posture] {what}: {'done' if why is None else why}  {json.dumps(dp.last, default=str)}", flush=True)
        print(f"[safety] {_receipt_line(rec)}", flush=True)
        return 0 if why is None and rec["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
