"""Synthetic teleop from the twin: a scripted operator stands in for the human, a tap records raw streams.

For testing the teleop route end to end without the robot. `TwinTap` records a twin run the way a recorder on the
real robot would: the joint stream at the robot's state rate and each camera at its own rate, every stream with its
own timestamps, written as a raw recording (recording.py). It is the twin teacher's `EpisodeRecorder` underneath
(the same state / command reading and the same camera renderer), sampled at the joint rate, with the cameras taken
at the first joint sample at or after each camera period (so camera timestamps jitter by up to one joint period,
as free-running cameras do).

`push_lid_closed` is the scripted operator for the close_box task: a closed gripper comes down beside the open
lid and pushes it over its hinge along the lid's arc. It reads the box's true pose (a human reads it by eye). It
is a stand-in to make data with, not a skill: nothing checks its path for clearance.

    rec_dir, verdict = record_synthetic("close_box", seed=3, out=folder)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.factory.episodes.adapter import ARM_SLICE, GRIP_SLICE, GRIPPERS, WAIST_SLICE
from roplay.factory.episodes.recorder import COLOR_CAMS, EpisodeRecorder
from roplay.factory.teleop.recording import RecordingMeta, StreamMeta, write_recording

DEVICE = "scripted operator in the twin (synthetic)"


class TwinTap(EpisodeRecorder):
    """Raw streams of one twin run (module doc). Use as `TwinTap(robot.profile).attach(robot)`, run, then `write(folder, ...)`."""

    def __init__(self, profile, camera_hz: Optional[float] = None,
                 cameras: Sequence[str] = tuple(c for c, _ in COLOR_CAMS.values()), shadows: bool = False,
                 image_size=None, joint_hz: Optional[float] = None):
        """profile: the robot's. joint_hz / camera_hz: None = the robot's own (its servo rate; each camera's rate_hz
        in the profile). image_size: as EpisodeRecorder (default: the sizes the twin teacher records; the real
        cameras are larger, and the intake fits either to the dataset's size)."""
        super().__init__(fps=joint_hz or profile.control.joint_servo_rate_hz, cameras=False, depth=False,
                         shadows=shadows, image_size=image_size)
        self.tap_cameras = list(cameras)
        self.cam_hz = {c: float(camera_hz or profile.cameras[c].rate_hz) for c in self.tap_cameras}
        self._key = {cam: key for key, (cam, _) in COLOR_CAMS.items()}
        self.cam_t: Dict[str, List[float]] = {c: [] for c in self.tap_cameras}
        self.cam_frames: Dict[str, List[np.ndarray]] = {c: [] for c in self.tap_cameras}

    def sample(self) -> None:
        super().sample()
        t = float(self.rows["timestamp"][-1])
        due = [c for c in self.tap_cameras if t + 1e-9 >= len(self.cam_t[c]) / self.cam_hz[c]]
        if due:
            f = self.observe(images=[self._key[c] for c in due])
            for c in due:
                self.cam_t[c].append(t)
                self.cam_frames[c].append(f[self._key[c]])

    def write(self, root: str | Path, *, task: str, layout: int, operator_ok: Optional[bool], notes: str = "",
              **extra: Any) -> Path:
        """Write what was tapped as a raw recording. extra: more meta fields (item, kind, ...)."""
        ad, a = self.ad, self.arrays()
        names = list(ad.joints)

        def joints(v: np.ndarray) -> np.ndarray:
            return np.concatenate([v[:, ARM_SLICE], v[:, WAIST_SLICE]], axis=1)

        def grips(v: np.ndarray) -> np.ndarray:
            return np.stack([[ad.grip_command(g, u) for u in v[:, GRIP_SLICE.start + k]]
                             for k, g in enumerate(GRIPPERS)], axis=1)

        cams = {c: (self.cam_t[c], np.stack(self.cam_frames[c])) for c in self.tap_cameras}
        meta = RecordingMeta(
            embodiment_id=ad.profile.embodiment_id, task=task, operator_ok=operator_ok, layout=layout, clock="twin",
            device=DEVICE, joints=StreamMeta(rate_hz=self.fps), notes=notes,
            cameras={c: StreamMeta(rate_hz=self.cam_hz[c], size=(fr.shape[2], fr.shape[1])) for c, (_, fr) in cams.items()},
            shadows=self.shadows, **extra)
        t = np.asarray(self.rows["timestamp"], np.float64)  # (the recorder's own sim times, not their float32 copy)
        return write_recording(root, meta, t=t, names=names,
                               position=joints(a["observation.state"]), command=joints(a["observation.commanded"]),
                               gripper_names=list(GRIPPERS), gripper_position=grips(a["observation.state"]),
                               gripper_command=grips(a["observation.commanded"]), cameras=cams)


# --- the scripted operator for close_box ------------------------------------------------------------------------
ARM = "right"
TIP_AHEAD_M = 0.010  # the fingertips are this far past the TCP along the gripper's approach axis (twin model)
FINGER_HALF_M = 0.014  # the push point stays this far off the lid's face while the face is upright (finger half-width)
PRESS_M = 0.003  # ... and this far into it when the lid lies shut (the last press)
PUSH_RADIUS_M = (0.08, 0.10)  # how far from the hinge the operator pushes (the lid is 0.125 m long)
PUSH_SPEED_RAD_S = (0.18, 0.25)  # the operator's joint speed, under the 0.3 rad/s cap
ARC_STEP_DEG = (5.0, 8.0)  # the push is given as way points this far apart along the lid's arc
ABOVE_M = 0.06  # the hand first rises this much, crosses over, then comes down beside the lid
BESIDE_M = (0.04, 0.02)  # where it comes down: this far before the lid's face, this far above the push point
RETREAT_M = 0.08  # and it lifts off this far at the end
IK_MISS_OK_M = 0.03  # a way point the IK misses by less than this is taken as it is (the push needs no precision)
DWELL_S = (0.2, 0.6)  # the operator's short stops (before the push, after it)
# gripper frame at the push: approach straight down, closing axis along the robot's y (the two closed fingers form
# a bar across the lid), columns x, y, z of the TCP in the world
PUSH_ROT = np.column_stack([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])


@dataclass(frozen=True)
class LidPush:
    """One way of closing the lid, as a person would plan it by eye: where the closed fingertips go (world, m)."""

    quat: np.ndarray  # the gripper's orientation for the whole push (w, x, y, z), world
    approach: Tuple[np.ndarray, ...]  # fingertip way points: over the box, then down beside the open lid
    arc: Tuple[np.ndarray, ...]  # along the lid's arc until it lies shut (the last one presses it)
    retreat: np.ndarray  # lifted off
    vel: float  # the operator's joint speed, rad/s
    dwell: Tuple[float, float]  # the short stops before and after the push, s

    @staticmethod
    def tcp(tip: np.ndarray) -> np.ndarray:
        """The TCP position that puts the fingertips at `tip` (the gripper points straight down)."""
        return np.asarray(tip, float) + [0.0, 0.0, TIP_AHEAD_M]


def lid_push(robot, item: str, rng: np.random.Generator) -> LidPush:
    """Plan the push for the box as it stands now. rng: the operator's variation (where on the lid it pushes, how
    fast, how finely, how long it pauses)."""
    import mujoco

    from roplay.sim.articulated import lid_angle

    m, d = robot.m, robot.d
    spec = robot.profile.arms[ARM]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, PUSH_ROT.reshape(-1))
    box = d.body(item).xmat.reshape(3, 3)
    bx, bz = box[:, 0].copy(), box[:, 2].copy()
    hinge = d.body(f"{item}_lid").xpos.copy()
    radius = float(rng.uniform(*PUSH_RADIUS_M))
    vel = float(rng.uniform(*PUSH_SPEED_RAD_S))
    step = float(rng.uniform(*ARC_STEP_DEG))
    dwell = (float(rng.uniform(*DWELL_S)), float(rng.uniform(*DWELL_S)))
    # the lid's height (hinge line to its top plate): the front site sits on the plate's outer face
    open_rad = lid_angle(m, d, item)
    lid_h = float((d.site(f"{item}_lid_front").xpos - hinge) @ _lid_axes(bx, bz, open_rad)[1])

    def push_point(deg: float) -> np.ndarray:
        a = math.radians(deg)
        u, n = _lid_axes(bx, bz, a)
        off = FINGER_HALF_M * math.sin(a) - PRESS_M * (1 - math.sin(a))
        return hinge + radius * u + (lid_h + off) * n

    start_deg = math.degrees(open_rad)
    beside = push_point(start_deg) + BESIDE_M[0] * _lid_axes(bx, bz, open_rad)[1] + [0.0, 0.0, BESIDE_M[1]]
    high = float(d.site(f"{spec.end_effector}_tcp").xpos[2]) + ABOVE_M
    arc = [push_point(float(deg)) for deg in np.arange(start_deg, 0.0, -step)] + [push_point(0.0)]
    return LidPush(quat=quat, approach=(np.array([beside[0], beside[1], high]), beside), arc=tuple(arc),
                   retreat=push_point(0.0) + [0.0, 0.0, RETREAT_M], vel=vel, dwell=dwell)


def push_lid_closed(robot, item: str, rng: np.random.Generator) -> None:
    """Close the clamshell's lid with a closed gripper (module doc): `lid_push`'s plan, each way point solved by
    the IK and reached by a blocking joint move."""
    from roplay.motion.ik import ArmIK

    spec = robot.profile.arms[ARM]
    grip = robot.profile.end_effectors[spec.end_effector]
    ik = ArmIK(robot.profile, robot.m, ARM, collisions=False)  # (the push touches the lid on purpose)
    plan = lid_push(robot, item, rng)

    def go(tip: np.ndarray) -> None:
        ik.sync(robot.d.qpos)
        res = ik.solve(plan.tcp(tip), plan.quat, ignore=(item,))
        if not res.ok and res.pos_err > IK_MISS_OK_M:
            raise RuntimeError(f"the scripted operator can't reach {np.round(tip, 3).tolist()}: {res.problems}")
        robot.move_joints(ik.joints, [res.q[j] for j in ik.joints], plan.vel)

    robot.command_end_effector(spec.end_effector, [grip.closed_command])
    for tip in plan.approach:
        go(tip)
    robot.wait(plan.dwell[0])
    for tip in plan.arc:
        go(tip)
    robot.wait(plan.dwell[1])
    go(plan.retreat)


def _lid_axes(bx: np.ndarray, bz: np.ndarray, angle: float) -> Tuple[np.ndarray, np.ndarray]:
    """(along the lid from the hinge, out of the lid's top face) for a lid opened by `angle` rad, in the world
    (roplay.sim.articulated: the lid turns about the box's +y from lying on the base toward the box's -x ... +x)."""
    return -math.cos(angle) * bx + math.sin(angle) * bz, math.sin(angle) * bx + math.cos(angle) * bz


def record_synthetic(task_name: str, seed: int, out: str | Path, *, shadows: bool = False, image_size=None,
                     camera_hz: Optional[float] = None, settle_s: float = 0.3, operator_seed: Optional[int] = None,
                     name: Optional[str] = None) -> Tuple[Path, Dict[str, Any]]:
    """One synthetic teleop episode of a learned task: the task's twin world for `seed`, its scripted operator,
    tapped as a raw recording under `out`. The operator's verdict in the meta is the task's own state check
    (a person would say ok / not ok by looking). Returns (the recording's folder, the check's verdict).
    A run the script cannot finish is still written, marked not ok (as a person would keep a failed try)."""
    from roplay.factory.teleop.tasks import task

    t = task(task_name)
    if t.operator is None:
        raise ValueError(f"the task {task_name!r} has no scripted operator")
    robot, kind, words = t.world(seed, t.item)
    tap = TwinTap(robot.profile, camera_hz=camera_hz, shadows=shadows, image_size=image_size).attach(robot)
    world0 = tap.world0
    note = ""
    try:
        t.operator(robot, t.item, np.random.default_rng(seed if operator_seed is None else operator_seed))
    except Exception as e:  # noqa: BLE001 -- a try that went wrong is a failed episode, with its reason
        note = f"{type(e).__name__}: {e}"[:200]
    robot._step(int(round(settle_s / robot.m.opt.timestep)))
    verdict = t.check(robot, t.item, world0)
    tap.detach()
    folder = Path(out) / (name or f"{task_name}_{seed:04d}")
    tap.write(folder, task=words, layout=int(seed), operator_ok=bool(verdict["ok"]), notes=note, item=t.item,
              kind=kind, learned_task=task_name, check=verdict)
    return folder, {**verdict, "note": note}
