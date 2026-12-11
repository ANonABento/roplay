"""A person's body motion on the robot's joints: general, from the robot's model and profile, not per gesture.

What is kept, part by part (only the parts the gesture uses are moved; the others are not commanded):

    torso   the chest's rotation from rest is the robot chest's rotation from its neutral pose, split over the
            torso joints by their own axes (read from the model: of a run of parallel joints the one nearest the
            chest takes the rotation, the others keep the stance)
    head    likewise the head's rotation relative to the chest, over the neck joints
    arms    the wrist's path relative to the shoulder, scaled by arm length (robot / person), and the elbow's
            direction; the hand's direction (wrist -> knuckles) on the gripper's axis and, where the source has
            the palm, the palm's normal on the gripper axis the embodiment's hand frame names (`hand_frame`,
            configs/gestures/hand_frames.yaml: for the OmniPicker its closing axis). Solved per key frame with the repo's IK
            pieces (mink; roplay.motion.ik's safe-range and collision limits and its gaps), the frame before as
            the start, so the arm moves continuously

Limits, without clipping the shape:
- a torso / neck joint whose track leaves its safe range is first *shifted* (the gesture is a change from rest:
  starting a little higher leaves room to nod down), and only if the range is too narrow *scaled* about rest
  (`fit_range`); both are reported per joint;
- the arms keep GAP_FACTOR x roplay.motion.ik's gaps to the robot itself and to whatever is in the twin they are
  solved in (roplay.factory.gesture.worlds.RETARGET_WORLD: the open world; what is in the way where it runs is
  the skill's to fit to, roplay.factory.gesture.skill);
- the joint low-pass does not undo that: where it brings a pair closer than the gaps, the IK's own frames are blended
  back in (`_keep_clear`);
- what the solved arms cannot fix (the torso leaning the chest or a resting arm into the table) is fixed by making the
  torso's and head's rotation smaller, the same share everywhere (`retarget`: `amplitude`), until the whole track
  is clear by the rehearsal gate's own measure (roplay.sim.gate.ClearanceGate, kinematically: `clearance_walk`); the
  torso only for a pair its rotation moves apart (`torso_moves`), the head only for a pair it is in.

Speed is not this module's: the result is key frames on the source's clock; roplay.factory.gesture.timing gives
the whole gesture one time scale under the robot's caps.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.factory.gesture.body import BodyMotion

AXES = "XYZ"
AXIS_TOL = 0.99  # a joint axis counts as a principal axis of the base frame when this aligned
RANGE_MARGIN = 0.01  # rad kept inside a joint's safe range by the range fit (the guard refuses the range's edge)
RANGE_EDGE = 0.002  # rad: the least any key frame keeps from a range's edge (roplay.robot.safety.project_to_safe's own)
# IK (mink): costs per metre / per radian of error. The wrist's path is the gesture; the elbow shapes the arm; the
# hand's direction comes after both (a 0.1 rad hand error weighs like a 1 cm wrist error). Measured on CMU 111_37
# (a wave), the fastest joint on the source's clock: 5.8 rad/s with no hand term, 7.6 at 0.05, 13.9 at 0.2, 21 with
# the palm too. Under a 0.3 rad/s cap that number is the gesture's time scale, so the hand term is kept small
W_WRIST, W_ELBOW, W_HAND = 1.0, 0.3, 0.1
W_POSTURE = 0.02  # toward the neutral arm, in what the three leave free
W_NEUTRAL = 1.0  # ... and by the share of the gesture the arm is NOT in (1 - weight): out of it, it is the neutral arm
# toward the arm of the key frame before: of two arms that serve the targets alike, the one that moved less. This is
# what keeps the wrist from flipping between key frames (a flip is a fast joint, and a fast joint slows the whole
# gesture down under the speed cap)
W_SMOOTH = 0.2
# Which gripper axis plays the person's palm, per embodiment, as data (configs/gestures/hand_frames.yaml; `hand_frame`).
# Rounds 1-2 left the palm off (USE_PALM) and, had it been on, put it on the gripper's other axis (normal to the
# fingers' plane): the twin's gripper shows its flat side along its closing axis (337 against 258 cm2 of silhouette),
# so that was a 90 deg turn about the hand's axis. Measured on the wave (CMU 111_37, 12-10, scripts/factory/
# gesture_hand_frames.py): the palm off, the gripper's flat side sat 29 deg (mean) off the person's palm; followed on
# the closing axis with one face kept (`choose_faces`), 7 deg, the hand's direction unchanged (median 10 deg)
HAND_FRAMES = Path(__file__).resolve().parents[3] / "configs" / "gestures" / "hand_frames.yaml"
PALM_AXES = ("closing", "across")
# a gesture has no business near anything: the arms keep this many times roplay.motion.ik's gaps (to the world, to
# the robot itself), so the track between two key frames stays clear by the rehearsal gate's own gaps too
GAP_FACTOR = 2.0
IK_DT = 1.0  # a Gauss-Newton step per iteration
IK_DAMPING = 1e-3
IK_LM = 1.0  # Levenberg-Marquardt damping on the frame tasks (roplay.motion.ik's hand task uses the same)
# rad per iteration: at the hand (0.8 m out) under half the distance at which the collision limit starts to see a
# pair (roplay.motion.ik.COLLISION_LOOK, 0.10 m), so an iteration cannot step through what it has not seen yet
IK_STEP_MAX = 0.05
IK_SETTLE = 1e-4  # rad: an iteration that moves no joint more than this has converged
IK_ITERS = 80  # per key frame at most (it starts from the frame before; the first frame from neutral)
# the torso's / head's rotation is made smaller by this factor per try until the track is clear, at most this often
AMPLITUDE_STEP, AMPLITUDE_TRIES = 0.85, 14
CLEAR_SLACK_M = 0.0  # m the retargeted key frames keep over the gaps the skill's fit will ask of the tape
CLEAR_STEP_RAD = 0.02  # the clearance check interpolates key frames so no joint steps more than this between checks
# The joint low-pass (`_lowpass`) may round a corner the IK took to keep the arms apart: two arms crossed at the wrists
# (a dance) came 23 mm apart as solved and 10 mm after the smoothing (12 needed). Where the smoothed track is closer
# than the gaps the IK's own frames are blended back in (`_keep_clear`), over one period of the low-pass's cut-off
# either side of each such frame (a raised cosine), widened by this factor per try while it is still not clear
KEEP_CLEAR_WIDEN, KEEP_CLEAR_TRIES = 2.0, 3
SIDE_OF = {"left": "l", "right": "r"}  # profile arm name -> the track's side


def _unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


@dataclass(frozen=True)
class HandFrame:
    """How the person's hand frame maps onto one embodiment's gripper (configs/gestures/hand_frames.yaml)."""
    palm_axis: str  # "closing" | "across" (PALM_AXES): the gripper axis the person's palm normal goes on
    faces: int = 2  # 2: either face of it will do (the face nearer where the gesture starts is kept)
    roll_deg: float = 0.0  # a further turn about the hand's direction

    def local(self, arm: "ArmGeom") -> Optional[np.ndarray]:
        """The palm axis in the arm's wrist body frame (None: the gripper's axes are not known)."""
        if arm.side_axis is None:
            return None
        return arm.side_axis if self.palm_axis == "closing" else _unit(np.cross(arm.hand_axis, arm.side_axis))


@lru_cache(maxsize=None)
def _hand_frames(path: str) -> Dict[str, Dict[str, Any]]:
    import yaml

    return yaml.safe_load(Path(path).read_text()) or {}


def hand_frame(profile, path: Path = HAND_FRAMES) -> Optional[HandFrame]:
    """The embodiment's hand frame mapping, or None (it has none: the palm is not followed)."""
    d = _hand_frames(str(path)).get(profile.embodiment_id)
    if not d:
        return None
    if d.get("palm_axis") not in PALM_AXES or int(d.get("faces", 2)) not in (1, 2):
        raise ValueError(f"{path}: {profile.embodiment_id}: palm_axis must be one of {PALM_AXES}, faces 1 or 2 ({d})")
    return HandFrame(str(d["palm_axis"]), int(d.get("faces", 2)), float(d.get("roll_deg", 0.0)))


def scale_rotations(R: np.ndarray, a) -> np.ndarray:
    """Each (T, 3, 3) rotation with its angle scaled by a (a number, or one per rotation), about the same axis."""
    from scipy.spatial.transform import Rotation

    a = np.asarray(a, float)
    if a.ndim == 0 and float(a) == 1.0:
        return R
    return Rotation.from_rotvec(Rotation.from_matrix(R).as_rotvec() * (a[:, None] if a.ndim else float(a))).as_matrix()


def fit_range(q: np.ndarray, rest: float, lo: float, hi: float, margin: float = RANGE_MARGIN) -> Tuple[np.ndarray, float, float]:
    """A joint's track brought inside [lo, hi] without clipping: (track, scale, shift). The track is rest + e(t).
    If e's span fits the range it is only shifted (the least shift that fits); else it is first scaled about rest
    to the range's width. scale 1 and shift 0: untouched."""
    lo, hi = lo + margin, hi - margin
    e = np.asarray(q, float) - rest
    span, room = float(e.max() - e.min()), hi - lo
    k = 1.0 if span <= room or span <= 0 else room / span
    c_lo, c_hi = lo - rest - k * float(e.min()), hi - rest - k * float(e.max())
    c = float(np.clip(0.0, c_lo, c_hi))
    return rest + c + k * e, k, c


@dataclass
class ArmGeom:
    name: str  # the profile's arm name
    side: str  # "l" / "r"
    joints: List[str]
    shoulder: int  # body ids: where the shoulder's axes meet, the elbow, the wrist
    elbow: int
    wrist: int
    upper_m: float
    fore_m: float
    shoulder_in_chest: np.ndarray  # the shoulder in the chest body's frame
    hand_axis: np.ndarray  # unit, wrist body frame: wrist -> tool centre
    side_axis: Optional[np.ndarray]  # unit, wrist body frame: across the fingers (None: no fingertip sites)
    geoms: List[int]  # the collision geoms of the links that swing (the first two links sit on the torso)

    @property
    def length_m(self) -> float:
        return self.upper_m + self.fore_m


class RobotBody:
    """The robot's body as the retarget needs it, read from the model and the profile: the chest and head bodies,
    the torso and neck joints with their axes, each arm's shoulder / elbow / wrist and lengths. Rotations are
    "from the zero configuration, in the base's axes" (x forward, y left, z up: the person's heading frame)."""

    def __init__(self, profile, model: mujoco.MjModel, qpos: np.ndarray):
        self.profile, self.m = profile, model
        self.d = mujoco.MjData(model)
        self.d.qpos[:] = qpos
        self.base = model.body(profile.base_frame).id
        d0 = mujoco.MjData(model)
        d0.qpos[:] = qpos
        for j in profile.joints:
            d0.qpos[model.jnt_qposadr[model.joint(j).id]] = 0.0
        mujoco.mj_kinematics(model, d0)
        self._base0 = d0.xmat[self.base].reshape(3, 3).copy()
        self._R0 = {b: self._base0.T @ d0.xmat[b].reshape(3, 3) for b in range(model.nbody)}
        self._axis0 = {j: self._base0.T @ d0.xaxis[model.joint(j).id] for j in profile.joints}
        self.torso_joints, self.head_joints = list(profile.groups["body"]), list(profile.groups["head"])
        self.head = int(model.jnt_bodyid[model.joint(self.head_joints[-1]).id])
        firsts = [int(model.jnt_bodyid[model.joint(a.joints[0]).id]) for a in profile.arms.values()]
        self.chest = self._common_ancestor([int(model.body_parentid[b]) for b in firsts])
        mujoco.mj_kinematics(model, self.d)
        self.arms: Dict[str, ArmGeom] = {SIDE_OF.get(n, n[0]): self._arm(n) for n in profile.arms}

    # --- the tree -----------------------------------------------------------------------------------------------
    def _ancestors(self, b: int) -> List[int]:
        out = [b]
        while b != 0:
            b = int(self.m.body_parentid[b])
            out.append(b)
        return out

    def _common_ancestor(self, bodies: Sequence[int]) -> int:
        chains = [self._ancestors(b) for b in bodies]
        return next(b for b in chains[0] if all(b in c for c in chains[1:]))

    def _below(self, root: int) -> List[int]:
        return [b for b in range(self.m.nbody) if root in self._ancestors(b)]

    def _arm(self, name: str) -> ArmGeom:
        """A 7-joint shoulder-elbow-wrist arm (3 + 1 + 3): the shoulder is where the second joint sits (the first
        three axes meet there), the elbow the fourth joint, the wrist the last joint's body (the last two axes
        meet at its origin)."""
        m, d = self.m, self.d
        spec = self.profile.arms[name]
        joints = list(spec.joints)
        if len(joints) != 7:
            raise ValueError(f"arm {name!r} has {len(joints)} joints: the retarget reads a 3 + 1 + 3 arm")
        body = lambda k: int(m.jnt_bodyid[m.joint(joints[k]).id])  # noqa: E731
        sh, el, wr = body(1), body(3), body(6)
        chest_R, chest_p = d.xmat[self.chest].reshape(3, 3), d.xpos[self.chest]
        wr_R = d.xmat[wr].reshape(3, 3)
        tcp = m.site(f"{spec.end_effector}_tcp").id
        hand_axis = _unit(wr_R.T @ (d.site_xpos[tcp] - d.xpos[wr]))
        below = set(self._below(wr))
        tips = [s for s in range(m.nsite) if s != tcp and int(m.site_bodyid[s]) in below and "tip" in m.site(s).name]
        side_axis = None
        if len(tips) == 2:
            v = wr_R.T @ (d.site_xpos[tips[0]] - d.site_xpos[tips[1]])
            v = v - np.dot(v, hand_axis) * hand_axis
            side_axis = _unit(v) if np.linalg.norm(v) > 1e-6 else None
        swing = set(self._below(body(2)))
        geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in swing
                 and (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
        return ArmGeom(name, SIDE_OF.get(name, name[0]), joints, sh, el, wr,
                       float(np.linalg.norm(d.xpos[el] - d.xpos[sh])), float(np.linalg.norm(d.xpos[wr] - d.xpos[el])),
                       chest_R.T @ (d.xpos[sh] - chest_p), hand_axis, side_axis, geoms)

    # --- rotations from the zero configuration ------------------------------------------------------------------
    def set(self, q: Dict[str, float]) -> None:
        for n, v in q.items():
            self.d.qpos[self.m.jnt_qposadr[self.m.joint(n).id]] = v
        mujoco.mj_kinematics(self.m, self.d)

    def rot(self, body: int) -> np.ndarray:
        """`body`'s rotation from the zero configuration, in the base's axes (current state)."""
        Rb = self.d.xmat[self.base].reshape(3, 3)
        return Rb.T @ self.d.xmat[body].reshape(3, 3) @ self._R0[body].T

    def head_in_chest(self) -> np.ndarray:
        return self.rot(self.chest).T @ self.rot(self.head)

    def anat_to_chest(self) -> np.ndarray:
        """Vectors in the chest's anatomical axes (forward, left, up when upright) -> the chest body's frame."""
        return self._R0[self.chest].T

    def chain(self, joints: Sequence[str]) -> List[Tuple[int, List[Tuple[str, float]]]]:
        """The joints as runs of parallel axes, base to tip: [(axis index, [(joint, sign), ...]), ...]."""
        runs: List[Tuple[int, List[Tuple[str, float]]]] = []
        for j in joints:
            a = self._axis0[j]
            k = int(np.argmax(np.abs(a)))
            if abs(a[k]) < AXIS_TOL:
                raise ValueError(f"{j}: its axis {np.round(a, 2)} is not along a base axis at the zero configuration; "
                                 f"this retarget reads torso / neck joints that are")
            if runs and runs[-1][0] == k:
                runs[-1][1].append((j, float(np.sign(a[k]))))
            else:
                runs.append((k, [(j, float(np.sign(a[k])))]))
        if len(runs) != 3 or len({k for k, _ in runs}) != 3:
            raise ValueError(f"joints {list(joints)} do not make three different rotation axes "
                             f"({''.join(AXES[k] for k, _ in runs)}): this retarget splits a rotation over exactly three")
        return runs

    def chain_track(self, R: np.ndarray, joints: Sequence[str], neutral: Dict[str, float]) -> Dict[str, np.ndarray]:
        """The joint tracks that give the (T, 3, 3) rotations R (from the zero configuration): per run of parallel
        joints the last one carries the run's angle, the others stay at neutral."""
        from scipy.spatial.transform import Rotation

        runs = self.chain(joints)
        e = np.unwrap(Rotation.from_matrix(R).as_euler("".join(AXES[k] for k, _ in runs)), axis=0)
        out: Dict[str, np.ndarray] = {}
        for col, (_, js) in enumerate(runs):
            (carry, sign), others = js[-1], js[:-1]
            out[carry] = sign * (e[:, col] - sum(s * neutral[j] for j, s in others))
        return out


MIRROR = np.diag([1.0, -1.0, 1.0])  # the robot's own sagittal plane: its base frame's y (left) -> -y


def mirror_map(body: RobotBody, joints: Sequence[str]) -> Dict[str, Tuple[str, float]]:
    """{joint: (its mirror joint, sign)}: the same motion seen in a mirror (the robot's sagittal plane) is the
    mirror joint at sign x the joint's angle. Read from the model: an arm's k-th joint mirrors the other arm's
    k-th, a torso / neck joint itself; a rotation about axis a mirrors to one about -M a, so the sign is
    -(M a . a_mirror), which must be +-1 (else the joints are not mirror images: ValueError)."""
    pair: Dict[str, str] = {}
    for s, o in (("l", "r"), ("r", "l")):
        if s in body.arms and o in body.arms:
            pair.update(zip(body.arms[s].joints, body.arms[o].joints))
    out: Dict[str, Tuple[str, float]] = {}
    for j in joints:
        m = pair.get(j, j)
        c = float(np.dot(MIRROR @ body._axis0[j], body._axis0[m]))
        if abs(c) < AXIS_TOL:
            raise ValueError(f"{j} and {m} are not mirror images (their axes: {np.round(c, 3)} of a mirror's)")
        out[j] = (m, -float(np.sign(c)))
    return out


@dataclass
class Retargeted:
    """Key frames on the source's clock: `Q[t]` are the commanded joints `names` at t / fps."""
    names: List[str]
    Q: np.ndarray  # (T, len(names))
    fps: float
    parts: List[str]  # the parts moved: of torso, head, l_arm, r_arm
    part_joints: Dict[str, List[str]]
    report: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return max(0, len(self.Q) - 1) / self.fps


def part_joints(body: RobotBody, parts: Sequence[str], torso: Dict[str, np.ndarray], head: Dict[str, np.ndarray]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for p in parts:
        if p == "torso":
            out[p] = [j for j in body.torso_joints if j in torso]
        elif p == "head":
            out[p] = [j for j in body.head_joints if j in head]
        else:
            out[p] = list(body.arms[p[0]].joints)
    return out


class Retargeter:
    """One robot in one twin world (a SimRobot at the neutral pose). `solve` retargets a BodyMotion at a given
    torso / head amplitude; `clearance` checks a joint track against that world by the rehearsal gate's measure."""

    def __init__(self, robot, neutral: Dict[str, float], palm: bool = True):
        import mink

        from roplay.motion.ik import COLLISION_GAP, COLLISION_LOOK, ROBOT_PREFIXES, SELF_GAP, CollisionLimit, SafetyLimit

        self.robot, self.profile, self.neutral = robot, robot.profile, dict(neutral)
        # the palm is followed where the embodiment says which gripper axis plays it (and the source has a palm)
        self.hand = hand_frame(robot.profile) if palm else None
        self.faces: Dict[str, float] = {}  # per arm side, the palm face to keep (`choose_faces`); absent: chosen at the start
        # own copy: every collision geom collides with everything (the twin turns robot-robot off), as ArmIK does
        m = copy.deepcopy(robot.m)
        coll = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        m.geom_contype[coll], m.geom_conaffinity[coll] = 1, 1
        self.m = m
        self.qpos0 = np.array(robot.d.qpos, float)
        for n, v in self.neutral.items():
            self.qpos0[m.jnt_qposadr[m.joint(n).id]] = v
        self.body = RobotBody(self.profile, m, self.qpos0)
        self.cfg = mink.Configuration(m)
        self._mink, self._gaps = mink, (COLLISION_GAP, SELF_GAP, COLLISION_LOOK)
        self._Safety, self._Collision = SafetyLimit, CollisionLimit
        bodyname = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
        solid = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
        self._world = [g for g in solid if not bodyname(g).startswith(ROBOT_PREFIXES)]
        self._robot = [g for g in solid if bodyname(g).startswith(ROBOT_PREFIXES)]

    def _adr(self, j: str) -> int:
        return int(self.m.jnt_qposadr[self.m.joint(j).id])

    # --- torso and head: direct ---------------------------------------------------------------------------------
    def _direct(self, motion: BodyMotion, parts: Sequence[str], amp: Dict[str, float], env: np.ndarray):
        """(torso tracks, head tracks, per-joint range fits). env: (T,) 0..1, the share of the motion in force at
        each frame (0: the neutral pose): it scales the rotations and any shift of the range fit."""
        body, P = self.body, self.profile
        body.set(self.neutral)
        chest_n, head_n = body.rot(body.chest), body.head_in_chest()
        torso: Dict[str, np.ndarray] = {}
        head: Dict[str, np.ndarray] = {}
        fits: Dict[str, Dict[str, float]] = {}
        if "torso" in parts:
            R = np.einsum("tij,jk->tik", scale_rotations(motion.torso, amp.get("torso", 1.0) * env), chest_n)
            torso = body.chain_track(R, body.torso_joints, self.neutral)
        if "head" in parts and motion.head is not None:
            R = np.einsum("tij,jk->tik", scale_rotations(motion.head, amp.get("head", 1.0) * env), head_n)
            head = body.chain_track(R, body.head_joints, self.neutral)
        for tracks in (torso, head):
            for j in list(tracks):
                lo, hi = P.safe_range(j)
                rest = float(self.neutral[j])
                fitted, k, c = fit_range(tracks[j], rest, lo, hi)
                # (the shift comes in with the envelope: the track still starts and ends on the neutral pose)
                tracks[j] = fitted - c + c * env
                fits[j] = {"scale": round(k, 3), "shift_rad": round(c, 4)}
        return torso, head, fits

    # --- the arms: IK -------------------------------------------------------------------------------------------
    def _arm_tasks(self, arm: ArmGeom):
        mink, chest = self._mink, self.m.body(self.body.chest).name
        wrist = mink.RelativeFrameTask(self.m.body(arm.wrist).name, "body", chest, "body", position_cost=W_WRIST,
                                       orientation_cost=0.0, lm_damping=IK_LM)
        elbow = mink.RelativeFrameTask(self.m.body(arm.elbow).name, "body", chest, "body", position_cost=W_ELBOW,
                                       orientation_cost=0.0, lm_damping=IK_LM)
        return wrist, elbow

    def _limits(self, arms: Sequence[ArmGeom]):
        world_gap, self_gap, look = self._gaps
        world_gap, self_gap = GAP_FACTOR * world_gap, GAP_FACTOR * self_gap
        limits = [self._Safety(self.m, self.profile, [j for a in arms for j in a.joints])]
        done: List[int] = []
        for a in arms:
            mine = list(a.geoms)
            own = set(self.body._below(int(self.m.jnt_bodyid[self.m.joint(a.joints[0]).id])))
            rest = [g for g in self._robot if int(self.m.geom_bodyid[g]) not in own and g not in done]
            for others, gap in ((self._world, world_gap), (rest, self_gap)):
                if mine and others:
                    limits.append(self._Collision(self.m, [(mine, others)], minimum_distance_from_collisions=gap,
                                                  collision_detection_distance=look))
            done += mine
        return limits

    def _rel(self, body: int) -> Tuple[np.ndarray, np.ndarray]:
        """(rotation, position) of `body` in the chest body's frame, current IK state."""
        d = self.cfg.data
        Rc, pc = d.xmat[self.body.chest].reshape(3, 3), d.xpos[self.body.chest]
        return Rc.T @ d.xmat[body].reshape(3, 3), Rc.T @ (d.xpos[body] - pc)

    def choose_faces(self, motion: BodyMotion, parts: Optional[Sequence[str]] = None,
                     env: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Per arm whose palm is followed (a two-faced gripper), the face that asks the arm the least: solved both
        ways, the one whose joints' peak acceleration on the source's clock is lower is kept in `self.faces` (the
        acceleration is what times a gesture under the caps). Returns what was compared."""
        self.faces = {}
        if self.hand is None or self.hand.faces == 1:
            return {}
        first = self.solve(motion, parts, None, env)
        out: Dict[str, Any] = {}
        chosen = {k[0]: v.get("palm_face") for k, v in first.report["ik"].items() if isinstance(v, dict)}
        for side, face in chosen.items():
            if face is None:
                continue
            cols = [k for k, j in enumerate(first.names) if j in self.body.arms[side].joints]
            peak = lambda res: float(np.abs(np.diff(res.Q[:, cols], 2, axis=0)).max()) * res.fps ** 2  # noqa: E731
            self.faces = {**{s: f for s, f in chosen.items() if f is not None}, side: -face}
            other = self.solve(motion, parts, None, env)
            a, b = peak(first), peak(other)
            keep = face if a <= b else -face
            out[side] = {"face": keep, "peak_acc_rad_s2": {"first": round(a, 1), "other": round(b, 1)}}
            chosen[side] = keep
            if keep != face:
                first = other
        self.faces = {s: f for s, f in chosen.items() if f is not None}
        return out

    def _palm_target(self, arm: ArmGeom, R_now: np.ndarray, d: np.ndarray, palm, face: Optional[float]):
        """(the palm axis's target direction in the chest frame, the face used) or (None, face): the person's palm
        normal, square to the hand's direction, turned by the embodiment's roll, on the face kept for this arm
        (the first time: the face nearer to where the gripper's palm axis points now)."""
        from scipy.spatial.transform import Rotation

        p = self.hand.local(arm) if self.hand is not None else None
        if p is None or palm is None or not np.isfinite(palm).all():
            return None, face
        n = self.body.anat_to_chest() @ palm
        n = n - np.dot(n, d) * d
        if np.linalg.norm(n) <= 1e-3:  # (the palm along the hand's direction: says nothing about the roll)
            return None, face
        n = Rotation.from_rotvec(d * np.radians(self.hand.roll_deg)).apply(_unit(n))
        if face is None:
            face = 1.0 if self.hand.faces == 1 or float(np.dot(R_now @ p, n)) >= 0.0 else -1.0
        return face * n, face

    def _hand_rotation(self, arm: ArmGeom, R_now: np.ndarray, hand_dir, palm, face: Optional[float] = None
                       ) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """(the wrist body's rotation in the chest frame that points the gripper's axis along the hand's direction
        and, where the embodiment says which gripper axis is the palm and the source has one, that axis where the
        palm faces; the face kept). None: the source says nothing about the hand."""
        from scipy.spatial.transform import Rotation

        if hand_dir is None or not np.isfinite(hand_dir).all():
            return None, face
        A = self.body.anat_to_chest()
        d = _unit(A @ hand_dir)
        a = arm.hand_axis
        n, face = self._palm_target(arm, R_now, d, palm, face)
        if n is not None:
            p = self.hand.local(arm)
            return np.stack([d, n, np.cross(d, n)], 1) @ np.stack([a, p, np.cross(a, p)], 1).T, face
        cur = R_now @ a
        axis = np.cross(cur, d)
        s, c_ = float(np.linalg.norm(axis)), float(np.dot(cur, d))
        if s < 1e-9:
            return R_now, face
        return Rotation.from_rotvec(axis / s * np.arctan2(s, c_)).as_matrix() @ R_now, face

    def _arms(self, motion: BodyMotion, sides: Sequence[str], direct: Dict[str, np.ndarray], env: np.ndarray):
        """Solve the used arms over all key frames with the torso / head tracks prescribed. Each arm's targets are
        the person's, weighted by how much of the gesture the arm is in (ArmMotion.weight x env) against the
        neutral arm's own wrist / elbow: at weight 0 the arm is the neutral arm. Returns ({joint: track}, stats)."""
        mink, m, body = self._mink, self.m, self.body
        arms = [body.arms[s] for s in sides]
        T = len(motion)
        free = [int(m.jnt_dofadr[m.joint(j).id]) for a in arms for j in a.joints]
        frozen = [i for i in range(m.nv) if i not in free]
        freeze = [mink.DofFreezingTask(m, dof_indices=frozen)] if frozen else []
        cost = np.zeros(m.nv)
        cost[free] = 1.0
        dofs = {a.side: [int(m.jnt_dofadr[m.joint(j).id]) for j in a.joints] for a in arms}
        posture = mink.PostureTask(m, cost=cost * W_POSTURE)
        posture.set_target(self.qpos0)
        smooth = mink.PostureTask(m, cost=cost * W_SMOOTH)
        tasks = {a.side: self._arm_tasks(a) for a in arms}
        limits = self._limits(arms)
        A = body.anat_to_chest()
        q = self.qpos0.copy()
        self.cfg.update(q)
        rest = {a.side: (self._rel(a.wrist)[1].copy(), self._rel(a.elbow)[1].copy()) for a in arms}
        out = {j: np.zeros(T) for a in arms for j in a.joints}
        err = {a.side: {"wrist": np.zeros(T), "elbow": np.zeros(T), "hand": np.full(T, np.nan), "palm": np.full(T, np.nan)}
               for a in arms}
        # the palm face kept per arm (HandFrame.faces): as `choose_faces` set it, else the nearer at the first frame
        faces: Dict[str, Optional[float]] = {a.side: self.faces.get(a.side) for a in arms}
        stuck = 0
        for t in range(T):
            for j, track in direct.items():
                q[self._adr(j)] = track[t]
            self.cfg.update(q)
            smooth.set_target(q)
            goals = {}
            for a in arms:
                h = motion.arms[a.side]
                k = a.length_m / h.length_m
                w = float(h.weight[t] * env[t])
                goals[a.side] = ((1 - w) * rest[a.side][0] + w * (a.shoulder_in_chest + A @ (h.wrist[t] * k)),
                                 (1 - w) * rest[a.side][1] + w * (a.shoulder_in_chest + A @ (_unit(h.elbow[t]) * a.upper_m)),
                                 None if h.hand_dir is None else h.hand_dir[t], None if h.palm is None else h.palm[t], w)
            pull = np.zeros(m.nv)
            for a in arms:
                pull[dofs[a.side]] = W_POSTURE + W_NEUTRAL * (1.0 - goals[a.side][4])
            posture.set_cost(pull)
            for _ in range(IK_ITERS):
                for a in arms:
                    wrist, elbow = tasks[a.side]
                    p_w, p_e, hd, palm, w = goals[a.side]
                    R_now, _ = self._rel(a.wrist)
                    R_want, faces[a.side] = self._hand_rotation(a, R_now, hd, palm, faces[a.side])
                    wrist.set_orientation_cost(0.0 if R_want is None else W_HAND * w)
                    wrist.set_target(mink.SE3.from_rotation_and_translation(
                        mink.SO3.from_matrix(R_now if R_want is None else R_want), p_w))
                    Re_now, _ = self._rel(a.elbow)
                    elbow.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(Re_now), p_e))
                try:
                    v = mink.solve_ik(self.cfg, [x for pair in tasks.values() for x in pair] + [posture, smooth], IK_DT, "daqp",
                                      damping=IK_DAMPING, limits=limits, constraints=freeze)
                except mink.NoSolutionFound:  # the limits cannot all hold from here: keep the arm, count the frame
                    stuck += 1
                    break
                step = v * IK_DT
                big = float(np.abs(step).max())
                if big > IK_STEP_MAX:
                    step *= IK_STEP_MAX / big
                self.cfg.integrate_inplace(step / IK_DT, IK_DT)
                if big < IK_SETTLE:
                    break
            q = self.cfg.q.copy()
            for a in arms:
                p_w, p_e, hd, palm, _ = goals[a.side]
                R_now, p_now = self._rel(a.wrist)
                err[a.side]["wrist"][t] = np.linalg.norm(p_now - p_w)
                err[a.side]["elbow"][t] = np.linalg.norm(self._rel(a.elbow)[1] - p_e)
                if hd is not None and np.isfinite(hd).all():
                    cosang = float(np.clip(np.dot(R_now @ a.hand_axis, _unit(A @ hd)), -1, 1))
                    err[a.side]["hand"][t] = np.degrees(np.arccos(cosang))
                    n, _ = self._palm_target(a, R_now, _unit(A @ hd), palm, faces[a.side])
                    if n is not None:
                        err[a.side]["palm"][t] = np.degrees(np.arccos(float(np.clip(np.dot(R_now @ self.hand.local(a), n), -1, 1))))
                for j in a.joints:
                    out[j][t] = q[self._adr(j)]
        stats = {}
        for s, e in err.items():
            stats[f"{s}_arm"] = {
                "wrist_err_mm": {"median": round(float(np.median(e["wrist"])) * 1e3, 1),
                                 "max": round(float(e["wrist"].max()) * 1e3, 1)},
                "elbow_err_mm": {"median": round(float(np.median(e["elbow"])) * 1e3, 1)},
                "hand_dir_err_deg": (None if np.isnan(e["hand"]).all()
                                     else {"median": round(float(np.nanmedian(e["hand"])), 1),
                                           "max": round(float(np.nanmax(e["hand"])), 1)}),
                # (the palm axis against the person's palm, on the face kept; None: the palm is not followed)
                "palm_err_deg": (None if np.isnan(e["palm"]).all()
                                 else {"median": round(float(np.nanmedian(e["palm"])), 1),
                                       "max": round(float(np.nanmax(e["palm"])), 1)}),
                "palm_axis": None if self.hand is None else self.hand.palm_axis, "palm_face": faces.get(s),
                "arm_scale": round(body.arms[s].length_m / motion.arms[s].length_m, 3)}
        if stuck:
            stats["frames_without_solution"] = stuck
        return out, stats

    # --- the whole body -----------------------------------------------------------------------------------------
    def solve(self, motion: BodyMotion, parts: Optional[Sequence[str]] = None,
              amplitude: Optional[Dict[str, float]] = None, env: Optional[np.ndarray] = None) -> Retargeted:
        """`motion` on the robot's joints. parts: the parts to move (default: those the motion uses).
        amplitude: {"torso": a, "head": a}, the share of the torso's / head's rotation kept (default 1).
        env: (T,) 0..1, the share of the motion in force at each frame (roplay.factory.gesture.body.hold_ends: 0
        at the ends, so the track starts and ends on the neutral pose); default: 1 throughout."""
        amp = {"torso": 1.0, "head": 1.0, **(amplitude or {})}
        env = np.ones(len(motion)) if env is None else np.asarray(env, float)
        parts = [p for p in (motion.uses if parts is None else parts)
                 if not (p == "head" and motion.head is None) and not (p.endswith("_arm") and p[0] not in motion.arms)]
        torso, head, fits = self._direct(motion, parts, amp, env)
        direct = {**torso, **head}
        sides = [p[0] for p in parts if p.endswith("_arm")]
        arm_tracks, stats = self._arms(motion, sides, direct, env) if sides else ({}, {})
        pj = part_joints(self.body, parts, torso, head)
        names = [j for p in parts for j in pj[p]]
        tracks = {**direct, **arm_tracks}
        Q = np.stack([tracks[j] for j in names], 1) if names else np.zeros((len(motion), 0))
        # into the ranges with room to spare, then smoothed (a joint riding a limit leaves a corner, and a corner is an
        # acceleration the whole gesture would be slowed for), then the hair the smoothing carried back over
        solved = self._inside(names, Q, RANGE_MARGIN)
        Q = self._inside(names, _lowpass(solved, motion.fps), RANGE_EDGE)
        Q, kept = self._keep_clear(names, self._inside(names, solved, RANGE_EDGE), Q, motion.fps) if sides else (Q, None)
        report = {"parts": list(parts), "amplitude": {p: round(amp[p], 3) for p in ("torso", "head") if p in parts},
                  "range_fit": {j: f for j, f in fits.items() if f["scale"] != 1.0 or f["shift_rad"] != 0.0},
                  "ik": stats, "source_ranges": motion.ranges, **({"smoothing_undone": kept} if kept else {})}
        return Retargeted(names, Q, motion.fps, list(parts), pj, report)

    def _keep_clear(self, names: Sequence[str], solved: np.ndarray, smooth: np.ndarray,
                    fps: float) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
        """(the smoothed track with the solved one's frames blended back in where the smoothing took the arms
        closer than the gaps, what was done or None; KEEP_CLEAR_WIDEN). The blend is 1 at each such frame and falls
        off over a raised cosine; the solved frames there are the IK's, which kept GAP_FACTOR x the gaps."""
        from roplay.factory.gesture.body import SMOOTH_HZ

        world_gap, self_gap, _ = self._gaps
        gaps = dict(gap=world_gap + CLEAR_SLACK_M, self_gap=self_gap + CLEAR_SLACK_M)
        start = _with_neutral(self, solved, names)
        bad = [k - 1 for k in violating_rows(self.robot, names, _with_neutral(self, smooth, names), self.neutral, **gaps)
               if 1 <= k <= len(smooth)]
        if not bad:
            return smooth, None
        # (only where the IK's own frames are clear: elsewhere blending cannot help, and the caller's check reports it)
        ik_bad = set(k - 1 for k in violating_rows(self.robot, names, start, self.neutral, **gaps))
        bad = [k for k in bad if k not in ik_bad]
        if not bad:
            return smooth, None
        half = fps / SMOOTH_HZ
        t = np.arange(len(smooth))
        out, tries = smooth, 0
        while tries < KEEP_CLEAR_TRIES:
            d = np.min(np.abs(t[:, None] - np.asarray(bad)[None, :]), axis=1) / half
            w = np.where(d < 1.0, 0.5 * (1.0 + np.cos(np.pi * np.minimum(d, 1.0))), 0.0)
            out = self._inside(names, smooth + w[:, None] * (solved - smooth), RANGE_EDGE)
            tries += 1
            if not violating_rows(self.robot, names, _with_neutral(self, out, names), self.neutral, **gaps):
                break
            half *= KEEP_CLEAR_WIDEN
        return out, {"frames": len(bad), "first_s": round(bad[0] / fps, 2), "last_s": round(bad[-1] / fps, 2),
                     "half_width_s": round(half / fps, 3), "tries": tries}

    def _inside(self, names: Sequence[str], Q: np.ndarray, margin: float) -> np.ndarray:
        """Every row `margin` inside the profile's safe ranges and coupled limits (roplay.robot.safety.
        project_to_safe)."""
        from roplay.robot.safety import project_to_safe

        out = np.array(Q, float)
        for k, row in enumerate(out):
            fixed = project_to_safe(self.profile, dict(zip(names, row)), margin=margin)
            out[k] = [fixed[j] for j in names]
        return out

    def clearance(self, names: Sequence[str], Q: np.ndarray, step: float = CLEAR_STEP_RAD) -> Dict[str, Any]:
        """The joint track `Q` (rows of `names`) checked kinematically in this world by the rehearsal gate's own
        measure (its gaps to the world and to the robot itself, its exceptions for what is already close at the
        neutral pose): its report. The twin is put back as it was."""
        # (the planners' gaps, which the skill's own fit asks when it runs, and CLEAR_SLACK_M more: the tape's
        # spline is not exactly these key frames, and a track that is clear here must run whole there)
        world_gap, self_gap, _ = self._gaps
        return clearance_walk(self.robot, names, Q, start=self.neutral, step=step, gap=world_gap + CLEAR_SLACK_M,
                              self_gap=self_gap + CLEAR_SLACK_M)


def clearance_walk(robot, names: Sequence[str], Q: np.ndarray, start: Optional[Dict[str, float]] = None,
                   step: float = CLEAR_STEP_RAD, gap: Optional[float] = None, self_gap: Optional[float] = None) -> Dict[str, Any]:
    """Walk a twin kinematically (no physics) along the joint rows `Q` of `names` and return the rehearsal
    gate's report (roplay.sim.gate.ClearanceGate: its gaps to the world and to the robot itself, its exceptions
    for what is already close where the walk starts). start: joints set before the walk (default: as the twin
    is). Rows are interpolated so no joint steps more than `step` between two checks. gap / self_gap: other gaps
    than the gate's own. The twin is put back as it was."""
    from roplay.sim.gate import REHEARSE_GAP, SELF_GAP, ClearanceGate

    r = robot
    keep = r.d.qpos.copy()
    adr = [int(r.m.jnt_qposadr[r.m.joint(j).id]) for j in names]
    try:
        for n, v in (start or {}).items():
            r.d.qpos[r.m.jnt_qposadr[r.m.joint(n).id]] = v
        gate = ClearanceGate(r, gap=REHEARSE_GAP if gap is None else gap, self_gap=SELF_GAP if self_gap is None else self_gap)
        gate.check(clear=True)
        Q = np.asarray(Q, float)
        for a, b in zip(Q[:-1], Q[1:]):
            n = max(1, int(np.ceil(np.abs(b - a).max() / step)))
            for k in range(1, n + 1):
                r.d.qpos[adr] = a + (b - a) * k / n
                gate.check()
        return gate.report()
    finally:
        r.d.qpos[:] = keep
        mujoco.mj_kinematics(r.m, r.d)


def _lowpass(Q: np.ndarray, fps: float) -> np.ndarray:
    """The joint key frames low-passed as the keypoints were (zero phase, roplay.factory.gesture.body.SMOOTH_HZ):
    the solver's frame-to-frame chatter goes, the motion's own rhythm (already under that band) stays. The first
    and the last frame are kept exactly (the neutral pose)."""
    from scipy.signal import butter, sosfiltfilt

    from roplay.factory.gesture.body import SMOOTH_HZ, SMOOTH_ORDER

    if len(Q) <= 3 * (SMOOTH_ORDER + 1) * 2 or SMOOTH_HZ >= fps / 2 or not Q.shape[1]:
        return Q
    line = np.linspace(Q[0], Q[-1], len(Q))  # (filter the part that is zero at both ends: they stay put)
    return line + sosfiltfilt(butter(SMOOTH_ORDER, SMOOTH_HZ, fs=fps, output="sos"), Q - line, axis=0,
                              padtype="constant")


def retarget(rt: Retargeter, motion: BodyMotion, parts: Optional[Sequence[str]] = None,
             env: Optional[np.ndarray] = None) -> Tuple[Retargeted, Dict[str, Any]]:
    """`motion` retargeted and clear in the retargeter's world: (result, clearance report). While the track is not
    clear, the torso's rotation (then the head's) is made smaller by AMPLITUDE_STEP and it is solved again; the
    report's `amplitude` says what was kept. A track still not clear after AMPLITUDE_TRIES comes back with its
    report (`ok` false): the caller's to refuse."""
    amp = {"torso": 1.0, "head": 1.0}
    res = rt.solve(motion, parts, amp, env)
    rep = rt.clearance(res.names, _from_neutral(rt, res))
    tries = 0
    while not rep["ok"] and tries < AMPLITUDE_TRIES:
        # the torso carries the chest and everything on it: a smaller lean clears a pair only when one of the two is
        # on the chest and the other is not (the table, the base); two parts both on the chest (an arm and the other
        # arm, an arm and the chest: the arms are solved in the chest's frame) keep their distance whatever the lean.
        # A smaller head turn clears only pairs the head is in. Anything else is the solved arms' own, and no
        # amplitude fixes it
        torso_hit = any(torso_moves(rt, v["pair"]) for v in rep["violations"])
        head_hit = any(n.startswith("head_") for v in rep["violations"] for n in v["pair"].split("|"))
        part = ("torso" if "torso" in res.parts and torso_hit else
                ("head" if "head" in res.parts and head_hit else None))
        if part is None:
            break
        amp[part] *= AMPLITUDE_STEP
        tries += 1
        res = rt.solve(motion, parts, amp, env)
        rep = rt.clearance(res.names, _from_neutral(rt, res))
    res.report["clearance"] = {"ok": rep["ok"], "tries": tries, "violations": rep["violations"][:5],
                               "min_world_m": rep["min_world_m"], "min_self_m": rep["min_self_m"]}
    return res, rep


def retarget_held(rt: Retargeter, motion: BodyMotion, parts: Optional[Sequence[str]], hold_s: float,
                  tries: int = 4) -> Tuple[Retargeted, Dict[str, Any], np.ndarray, BodyMotion, float]:
    """`retarget` of `motion` with its ends held (roplay.factory.gesture.body.hold_ends) for at least hold_s, and
    longer while the robot's way between its neutral pose and the person's first / last pose is the fastest thing
    in the track: those two moves are the robot's own, not the person's, and must not be what slows the whole
    gesture down under the speed cap. Returns (result, clearance report, envelope, the held motion, the hold)."""
    from roplay.factory.gesture.body import hold_ends

    held, env = hold_ends(motion, hold_s)
    faces = rt.choose_faces(held, parts, env)
    for _ in range(tries):
        held, env = hold_ends(motion, hold_s)
        res, rep = retarget(rt, held, parts, env)
        if len(res.Q) < 3 or not res.Q.shape[1]:
            break
        v = np.abs(np.diff(res.Q, axis=0)).max(axis=1) * res.fps
        core = (env[1:] >= 1.0) & (env[:-1] >= 1.0)
        v_core, v_hold = float(v[core].max(initial=0.0)), float(v[~core].max(initial=0.0))
        if v_hold <= v_core or v_hold <= 0:
            break
        hold_s = hold_s * (v_hold / max(v_core, v_hold / 8.0)) * 1.1  # (at most 8x per try: a still core has no speed)
    res.report["hold_s"] = round(hold_s, 2)
    res.report["palm_faces"] = faces
    return res, rep, env, held, hold_s


def _from_neutral(rt: Retargeter, res: Retargeted) -> np.ndarray:
    """The key frames with the neutral pose before and after (the tape starts and ends there)."""
    return _with_neutral(rt, res.Q, res.names)


def torso_moves(rt: Retargeter, pair: str) -> bool:
    """Whether the torso's rotation changes how far apart the two bodies of a clearance report's pair ("a|b") are:
    one moves rigidly with the chest (it hangs below the torso joint nearest the chest) and the other does not. A
    name that is not a body of the model (e.g. space nobody saw) counts as not carried."""
    m, body = rt.m, rt.body
    moved = [int(m.jnt_bodyid[m.joint(j).id]) for j in body.torso_joints]
    below = set(body._below(max(moved, key=lambda b: len(body._ancestors(b))))) if moved else set(body._below(body.chest))

    def carried(name: str) -> bool:
        b = mujoco.mj_name2id(rt.m, mujoco.mjtObj.mjOBJ_BODY, name)
        return b >= 0 and b in below

    a, _, b = pair.partition("|")
    return carried(a) != carried(b)


def _with_neutral(rt: Retargeter, Q: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """Rows Q of `names` with the neutral pose before and after."""
    n = np.array([rt.neutral[j] for j in names], float)
    return np.vstack([n[None], Q, n[None]]) if len(Q) else n[None]


def violating_rows(robot, names: Sequence[str], Q: np.ndarray, start: Optional[Dict[str, float]] = None,
                   gap: Optional[float] = None, self_gap: Optional[float] = None) -> List[int]:
    """The rows of `Q` (joint rows of `names`) at which the rehearsal gate's measure (roplay.sim.gate.ClearanceGate,
    its exceptions for what is already close at `start`) finds a pair closer than its gap, checked at the rows
    themselves (no interpolation: for where, not whether; `clearance_walk` says whether). The twin is put back."""
    from roplay.sim.gate import REHEARSE_GAP, SELF_GAP, ClearanceGate

    r = robot
    keep = r.d.qpos.copy()
    adr = [int(r.m.jnt_qposadr[r.m.joint(j).id]) for j in names]
    row: List[str] = [""]
    try:
        for n, v in (start or {}).items():
            r.d.qpos[r.m.jnt_qposadr[r.m.joint(n).id]] = v
        gate = ClearanceGate(r, gap=REHEARSE_GAP if gap is None else gap, self_gap=SELF_GAP if self_gap is None else self_gap,
                             stage=lambda: row[0])
        gate.check(clear=True)
        for k, q in enumerate(np.asarray(Q, float)):
            row[0] = str(k)
            r.d.qpos[adr] = q
            gate.check()
        return sorted({int(v["stage"]) for v in gate.violations.values() if str(v["stage"]).isdigit()})
    finally:
        r.d.qpos[:] = keep
        mujoco.mj_kinematics(r.m, r.d)
