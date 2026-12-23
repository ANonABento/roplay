"""Record what a driven robot does as a raw teleop episode (roplay_teleop/1), through the Robot interface only.

`RawRecorder` reads the robot once per servo period (`tick`): every profile joint's measured and commanded
position, both grippers' readings, the gripper commands the controller sent, each stamped with `robot.now()`. A
`CameraReader` hands over whatever camera frames are new since the last tick, each with the camera's own stamp.
Nothing is aligned or resampled here: the intake (roplay/factory/teleop) does that and checks it.

    rec = RawRecorder(robot, TwinCameras(robot))      # or RobotCameras(robot, names) for a robot with camera_frame
    rec.start()
    ... every servo period, after the command went out:  rec.tick(controller.gripper_command)
    rec.write(folder, task="Close the lid of the burger box.", layout=3, operator_ok=True, device=source.device)

Camera readers:
    TwinCameras    the twin's cameras rendered at the dataset's size by the episode recorder's FastCams, taken at
                   the first tick at or after each camera period (as the synthetic tap does)
    RobotCameras   `robot.camera_frame(name)` whenever its stamp is new: any Robot that implements camera_frame
                   (the twin at full size; RealG2 once it has one, see docs/teleop_headset_run_sheet.md)
Frames are held in memory until `write` (a 40 s episode of three cameras at 192x320 is about 0.7 GB): a reader
of full-size cameras must shrink at capture (`RobotCameras(size=)`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from roplay.factory.teleop.recording import RecordingMeta, StreamMeta, write_recording

Frame = Tuple[str, float, np.ndarray]  # (camera, stamp s on the robot's clock, RGB uint8)


class CameraReader(Protocol):
    rates: Dict[str, float]  # camera -> its nominal rate (Hz)

    def start(self, now: float) -> None: ...

    def poll(self, now: float) -> List[Frame]:
        """The frames that are new since the last poll."""

    def close(self) -> None: ...


class NoCameras:
    rates: Dict[str, float] = {}

    def start(self, now: float) -> None:
        pass

    def poll(self, now: float) -> List[Frame]:
        return []

    def close(self) -> None:
        pass


def color_cameras() -> List[str]:
    """The robot cameras a training episode needs (the episode format's colour cameras)."""
    from roplay.factory.episodes.recorder import COLOR_CAMS

    return [cam for cam, _ in COLOR_CAMS.values()]


class TwinCameras:
    """The twin's colour cameras at the dataset's size (module doc)."""

    def __init__(self, robot, cameras: Optional[Sequence[str]] = None, image_size=None, shadows: bool = False,
                 camera_hz: Optional[float] = None):
        from roplay.factory.episodes.recorder import FastCams, camera_sizes

        sizes = dict(camera_sizes(image_size)[0].values())  # robot camera -> (h, w)
        self.cameras = list(cameras) if cameras is not None else list(sizes)
        self.rates = {c: float(camera_hz or robot.profile.cameras[c].rate_hz) for c in self.cameras}
        self.shadows = bool(shadows)
        self._fast = FastCams(robot, {c: sizes[c] for c in self.cameras}, {}, shadows=shadows)
        self._t0 = 0.0
        self._n = {c: 0 for c in self.cameras}

    def start(self, now: float) -> None:
        self._t0, self._n = now, {c: 0 for c in self.cameras}

    def poll(self, now: float) -> List[Frame]:
        out = []
        for c in self.cameras:
            if now - self._t0 + 1e-9 >= self._n[c] / self.rates[c]:
                out.append((c, now, self._fast.render(c)))
                self._n[c] += 1
        return out

    def render(self, camera: str) -> np.ndarray:
        """One frame now, outside the recording (the operator's view)."""
        return self._fast.render(camera)

    def close(self) -> None:
        self._fast.close()


class RobotCameras:
    """Frames through `robot.camera_frame` (module doc). size: (h, w) to shrink each frame to at capture."""

    def __init__(self, robot, cameras: Optional[Sequence[str]] = None, size: Optional[Tuple[int, int]] = None,
                 fit: str = "squash"):
        self.robot = robot
        self.cameras = list(cameras) if cameras is not None else color_cameras()
        self.rates = {c: float(robot.profile.cameras[c].rate_hz) for c in self.cameras}
        self.size, self.fit = size, fit
        self._stamp: Dict[str, Optional[float]] = {}

    def start(self, now: float) -> None:
        self._stamp = {c: None for c in self.cameras}

    def poll(self, now: float) -> List[Frame]:
        from roplay.factory.episodes.recorder import fit_image

        out = []
        for c in self.cameras:
            f = self.robot.camera_frame(c)
            if f.stamp != self._stamp.get(c):
                self._stamp[c] = f.stamp
                out.append((c, float(f.stamp), f.image if self.size is None else fit_image(f.image, self.size, self.fit)))
        return out

    def close(self) -> None:
        pass


class RawRecorder:
    def __init__(self, robot, cameras: Optional[CameraReader] = None, clock: str = "robot"):
        """clock: the name of the clock every stamp is on (the recording's meta): "robot", or "twin"."""
        P = robot.profile
        self.robot, self.cams, self.clock = robot, cameras or NoCameras(), clock
        self.joints: List[str] = list(P.joints)
        self.grippers: List[str] = list(P.end_effectors)
        self.rate_hz = float(P.control.joint_servo_rate_hz)
        self.recording = False
        self._clear()

    def _clear(self) -> None:
        self.t: List[float] = []
        self.position: List[List[float]] = []
        self.command: List[List[float]] = []
        self.grip_position: List[List[float]] = []
        self.grip_command: List[List[float]] = []
        self.cam_t: Dict[str, List[float]] = {c: [] for c in self.cams.rates}
        self.cam_frames: Dict[str, List[np.ndarray]] = {c: [] for c in self.cams.rates}

    def start(self) -> None:
        self._clear()
        self.cams.start(self.robot.now())
        self.recording = True

    def tick(self, gripper_command: Mapping[str, float]) -> None:
        """One sample of every stream that has something new. Call once per servo period, after the command."""
        if not self.recording:
            return
        r = self.robot
        now = float(r.now())
        self.t.append(now)
        self.position.append(list(r.joint_positions(self.joints)))
        self.command.append(list(r.commanded_positions(self.joints)))
        self.grip_position.append([float(r.end_effector_state(g).position[0]) for g in self.grippers])
        self.grip_command.append([float(gripper_command[g]) for g in self.grippers])
        for cam, stamp, image in self.cams.poll(now):
            self.cam_t[cam].append(stamp)
            self.cam_frames[cam].append(image)

    def stop(self) -> None:
        self.recording = False

    def __len__(self) -> int:
        return len(self.t)

    @property
    def seconds(self) -> float:
        return self.t[-1] - self.t[0] if len(self.t) > 1 else 0.0

    def write(self, root: str | Path, *, task: str, layout: int, operator_ok: Optional[bool], device: str = "",
              notes: str = "", **extra: Any) -> Path:
        """Write what was recorded as one raw episode folder. extra: more meta fields (item, kind, check, ...)."""
        if not self.t:
            raise RuntimeError("nothing was recorded")
        cams = {c: (self.cam_t[c], np.stack(self.cam_frames[c])) for c in self.cam_t if self.cam_frames[c]}
        meta = RecordingMeta(
            embodiment_id=self.robot.profile.embodiment_id, task=task, operator_ok=operator_ok, layout=int(layout),
            clock=self.clock, device=device, joints=StreamMeta(rate_hz=self.rate_hz), notes=notes,
            cameras={c: StreamMeta(rate_hz=self.cams.rates[c], size=(fr.shape[2], fr.shape[1]))
                     for c, (_, fr) in cams.items()}, **extra)
        return write_recording(root, meta, t=self.t, names=self.joints, position=np.asarray(self.position),
                               command=np.asarray(self.command), gripper_names=self.grippers,
                               gripper_position=np.asarray(self.grip_position),
                               gripper_command=np.asarray(self.grip_command), cameras=cams)
