"""What a teleop session drives: a Robot, its cameras, how a new episode's scene is set up, and (in the twin) the
task's own success check. The session (session.py) talks to a Rig and to nothing below it, so the twin and the
real robot differ in one setting:

    rig = make_rig("twin", task="close_box", layout=0)      # the learned task's twin world (factory/teleop/tasks.py)
    rig = make_rig("real", task="close_box")                # refuses: REAL_MISSING says what does not exist yet
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, Tuple

import numpy as np

from roplay.teleop.recorder import CameraReader, TwinCameras

REAL_MISSING = (
    "driving the real G2 from a teleop session is not wired up. Missing (docs/teleop_headset_run_sheet.md, "
    "'Before the real robot'): (1) a RealRig: RealG2(gdk.Robot(), scene) on the Thor with the dead-man armed, its "
    "reset = move_joints back to the start pose; (2) RealG2.camera_frame for head_color and both wrist cameras "
    "(GDK Camera.get_latest_image + timestamp_ns), which RobotCameras then reads; (3) joint-state and camera stamps "
    "on one clock (the GDK's ns stamps, not arrival times); (4) the sign-offs listed there. Nothing was run on "
    "the robot.")


class RealRigNotReady(NotImplementedError):
    pass


class Rig(Protocol):
    robot: Any  # roplay.robot.interface.Robot, with a MuJoCo model `m` (the twin, or RealG2's mirror) for the IK
    clock: str  # the recording's clock name
    words: str  # the task line
    touch: Tuple[str, ...]  # body-name prefixes the arm may touch (the task's item)

    def reset(self, layout: int) -> None:
        """Make the scene and the arm ready for an episode of this layout (the twin: a fresh world; the robot: the
        arm back at its start pose, a person resets the item)."""

    def cameras(self) -> CameraReader: ...

    def verdict(self) -> Optional[Dict[str, Any]]:
        """The task's automatic success check now ({"ok", "why", ...}), or None where there is none (the real
        robot: the operator's word is the verdict)."""

    def view(self) -> Optional[np.ndarray]:
        """An RGB picture of the scene for the operator's display, or None."""

    def meta(self) -> Dict[str, Any]:
        """Extra fields for a recording's meta (item, kind, learned_task, ...)."""

    def close(self) -> None: ...


class TwinRig:
    """A learned task's twin world, rebuilt for each layout (one layout = one seed of the task's world)."""

    clock = "twin"

    def __init__(self, task: str, layout: int = 0, image_size=None, shadows: bool = False,
                 view_camera: str = "head_color", viewer: Any = None, realtime: bool = False):
        """viewer: a MuJoCo passive viewer to show the twin in (mjpython on macOS), or None. realtime: the viewer's
        frames are paced to the twin's clock (SimRobot.realtime)."""
        from roplay.factory.teleop.tasks import task as find

        self.task = find(task)
        self.words, self.touch = self.task.words, (self.task.item,)
        self.image_size, self.shadows, self.view_camera = image_size, bool(shadows), view_camera
        self.viewer, self.realtime = viewer, bool(realtime)
        self.robot = None
        self._cams: Optional[TwinCameras] = None
        self._world0: Dict[str, Any] = {}
        self.layout = int(layout)
        self.reset(layout)

    def reset(self, layout: int) -> None:
        from roplay.factory.episodes.check import item_poses

        if self._cams is not None:
            self._cams.close()
        self.layout = int(layout)
        self.robot, self.kind, self.words = self.task.world(self.layout, self.task.item)
        self.robot.viewer, self.robot.realtime = self.viewer, self.realtime
        self._world0 = item_poses(self.robot)
        self._cams = TwinCameras(self.robot, image_size=self.image_size, shadows=self.shadows)

    def cameras(self) -> CameraReader:
        return self._cams

    def verdict(self) -> Optional[Dict[str, Any]]:
        return self.task.check(self.robot, self.task.item, self._world0)

    def view(self) -> Optional[np.ndarray]:
        return self._cams.render(self.view_camera)

    def meta(self) -> Dict[str, Any]:
        return {"item": self.task.item, "kind": self.kind, "learned_task": self.task.name, "shadows": self.shadows}

    def close(self) -> None:
        if self._cams is not None:
            self._cams.close()
            self._cams = None


def make_rig(kind: str, **kw: Any) -> Rig:
    """The one setting between the twin and the robot: kind "twin" | "real"."""
    if kind == "twin":
        return TwinRig(**kw)
    if kind == "real":
        raise RealRigNotReady(REAL_MISSING)
    raise ValueError(f"rig {kind!r}: twin | real")
