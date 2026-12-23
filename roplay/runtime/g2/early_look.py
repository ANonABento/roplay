"""The next look starts once the arm has left the head camera's view (cycle-time cut P6, 12-21; default off).

Today the look for an order's next item starts after the drop's whole retreat (freshlook: a frame counts only when it
was captured after the robot's last motion). But the camera only sees what is in its view: once every part of the
arm is out of the head camera's frustum, and stays out until the arm stops, a frame grabbed then shows the table as a
frame after the stop would. So with $ROPLAY_EARLY_LOOK=1:

- `ViewWatch` checks every servo tick of a drop's rise / retreat (RealG2.servo -> `view_watch`): forward kinematics of
  the commanded pose on a private MjData of the robot's model, every geom the moving arm joints carry (its bounding
  sphere, the planner's own conservative size) against the head camera's frustum -- the pose (T, camera -> robot
  frame) and intrinsics of the session's last eyes look (`TabletopMeas.views`, what the camera saw then). Nothing
  scene-specific: the camera's own pinhole and the robot model's own geometry.
- The first tick with the whole arm out of view opens a "view clear" window in the motion gate
  (motion_gate.view_clear_open); every later tick of that stream that is still out of view moves its end on; a tick
  back in view, any gripper command, any motion of another loop, or any motion after the window closed drops it.
  The session starts the look for the next item at that first tick (TableLive's early look: the prelook's path).
- freshlook (and RealG2.check_scene) accept a frame captured after the robot's last motion record only when that
  window covers it: opened before the capture, still standing, and the last motion record no later than its end
  (motion_gate.moved_since). Off, or no window: exactly as before.

The twin's eyes render the table at the look pose (TwinEyes never draws the moving arm), so the twin can't show an
occlusion either way: the frustum test above is the guarantee, and on the robot the eyes' own robot mask stays as is.
"""

from __future__ import annotations

import math
import os
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from roplay.runtime.g2.swallowed import swallowed

ENV = "ROPLAY_EARLY_LOOK"


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip().lower() in ("1", "on", "true", "yes")


def frustum_planes(intrinsics: Sequence[float], size: Sequence[int]) -> np.ndarray:
    """The four side planes of a pinhole camera's view (camera frame: z forward, x right, y down) as inward unit
    normals through the optical centre: a point p is inside when n . p >= 0 for all four (and z > 0)."""
    fx, fy, cx, cy = (float(v) for v in intrinsics)
    w, h = float(size[0]), float(size[1])
    x0, x1 = (0.0 - cx) / fx, (w - cx) / fx  # x/z over the image
    y0, y1 = (0.0 - cy) / fy, (h - cy) / fy
    n = np.array([[1.0, 0.0, -x0], [-1.0, 0.0, x1], [0.0, 1.0, -y0], [0.0, -1.0, y1]])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def spheres_in_view(centres: np.ndarray, radii: np.ndarray, T: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """Which spheres (world centres (k, 3), radii (k,)) reach into the camera's view (T: camera -> world 4x4): in
    front of the camera (z > -r) and within r of the inside of every side plane. Conservative: a sphere near a corner
    of the pyramid can count as in view without being in it (never the other way)."""
    R, o = T[:3, :3], T[:3, 3]
    p = (centres - o) @ R  # world -> camera: R^T (c - o)
    r = radii[:, None]
    return (p[:, 2] > -radii) & np.all(p @ planes.T >= -r, axis=1)


class ViewWatch:
    """Per servo tick of the robot: is any geom of the moving arm in the head camera's view? `on_clear()` once, at the
    first tick with the whole arm out of view while `active()` says the phase counts (the drop's rise / retreat, the
    hand empty). Keeps the motion gate's view-clear window (`gate`: the motion_gate module RealG2 streams through)."""

    def __init__(self, model, views, joints: Dict[str, float], gate, active: Callable[[], bool],
                 on_clear: Callable[[], None], log: Callable[[str], None] = lambda s: None, lag_ticks: int = 0):
        """lag_ticks: the commanded pose must be out of view this many ticks in a row before the window opens -- the
        arm trails its command (speed_caps.tracking_lag_s), so the arm itself is out too (`lag_ticks_for`)."""
        import mujoco

        self.m, self.gate, self.active, self.on_clear, self.log = model, gate, active, on_clear, log
        self.lag_ticks = max(0, int(lag_ticks))
        self._run = 0  # out-of-view ticks in a row
        self.d = mujoco.MjData(model)
        self.cams = [(np.asarray(v.T, float), frustum_planes(v.intrinsics, v.size)) for v in views]
        self._adr: Dict[str, int] = {}
        for n, v in joints.items():  # the rest of the robot (torso, head, the other arm) as it stands now
            a = self._qadr(n)
            if a is not None:
                self.d.qpos[a] = float(v)
        self._geoms: Optional[np.ndarray] = None
        self._names: Optional[tuple] = None
        self.fired = False
        self.ticks = 0
        self.clear_ticks = 0
        self.dropped = 0
        self.fired_tick: Optional[int] = None

    def _qadr(self, name: str) -> Optional[int]:
        if name not in self._adr:
            try:
                self._adr[name] = int(self.m.jnt_qposadr[self.m.joint(name).id])
            except (KeyError, ValueError):
                self._adr[name] = -1
        a = self._adr[name]
        return None if a < 0 else a

    def _arm_geoms(self, names: Sequence[str]) -> np.ndarray:
        """Every geom on a body the joints `names` move (their bodies and everything below), as path_geoms takes them."""
        m = self.m
        roots = set()
        for n in names:
            try:
                roots.add(int(m.jnt_bodyid[m.joint(n).id]))
            except (KeyError, ValueError):
                continue

        def moved(b: int) -> bool:
            while True:
                if b in roots:
                    return True
                if b == 0:
                    return False
                b = int(m.body_parentid[b])

        bodies = {b for b in range(m.nbody) if moved(b)}
        return np.array([g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies], int)

    def in_view(self, names: Sequence[str], positions: Sequence[float]) -> bool:
        """Is any geom the joints `names` carry, at `positions`, in any of the views?"""
        import mujoco

        key = tuple(names)
        if key != self._names:
            self._names, self._geoms = key, self._arm_geoms(names)
        if self._geoms is None or not len(self._geoms) or not self.cams:
            return True  # (nothing to judge by: in view, as far as we know)
        for n, v in zip(names, positions):
            a = self._qadr(n)
            if a is not None:
                self.d.qpos[a] = float(v)
        mujoco.mj_kinematics(self.m, self.d)
        c = self.d.geom_xpos[self._geoms]
        r = self.m.geom_rbound[self._geoms]
        return any(bool(spheres_in_view(c, r, T, pl).any()) for T, pl in self.cams)

    def tick(self, names: Sequence[str], positions: Sequence[float]) -> None:
        """One servo tick (after it was sent). Never raises (a watch is never worth a tick)."""
        try:
            self.ticks += 1
            if not self.active():
                self._run = 0
                if self.gate.view_clear_state() == "open":
                    self.gate.view_clear_drop()  # (a tick outside the phase: the window doesn't cover it)
                return
            if self.in_view(names, positions):
                self._run = 0
                if self.gate.view_clear_state() == "open":
                    self.gate.view_clear_drop()
                    self.dropped += 1
                return
            self.clear_ticks += 1
            self._run += 1
            if self.gate.view_clear_state() == "open":
                self.gate.view_clear_extend()
                return
            if self._run <= self.lag_ticks:  # (the arm itself trails the command: not out yet for sure)
                return
            self.gate.view_clear_open()
            if not self.fired:
                self.fired, self.fired_tick = True, self.ticks
                self.on_clear()
        except Exception as e:  # noqa: BLE001
            self.log(f"[early look] watch tick skipped: {type(e).__name__}: {e}")

    def close(self) -> None:
        """The watched phase is over: the window (if any) ends here; any motion after it drops it."""
        try:
            self.gate.view_clear_close()
        except Exception as swx:  # noqa: BLE001
            swallowed("early look: close the view-clear window", swx)

    def summary(self) -> Dict[str, object]:
        return {"ticks": self.ticks, "clear_ticks": self.clear_ticks, "fired_tick": self.fired_tick,
                "dropped": self.dropped}


def lag_ticks_for(profile) -> int:
    """Ticks the arm may trail its command by, twice over: 2 x speed_caps.tracking_lag_s at the servo rate."""
    lag = float(getattr(getattr(profile, "speed_caps", None), "tracking_lag_s", 0.1) or 0.1)
    return int(math.ceil(2.0 * lag * float(profile.control.joint_servo_rate_hz)))


def views_of(meas) -> List:
    """The head views of a look (TabletopMeas.views) the watch judges by: every view with a camera pose."""
    out = []
    for v in getattr(meas, "views", None) or []:
        try:
            T = np.asarray(v.T, float)
            if T.shape == (4, 4) and all(math.isfinite(x) for x in T.ravel()):
                out.append(v)
        except Exception:  # noqa: BLE001
            continue
    return out
