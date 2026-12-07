"""Record a twin run as a training episode at a fixed rate, without changing what the run does.

`EpisodeRecorder.attach(robot, skills)` hooks ONE SimRobot instance (instance attributes over its methods;
the SimRobot / SimSkills classes are untouched):
- `robot._step` (every physics step of every servo tick, blocking move, wait and settle goes through it): each
  call is cut at the sample boundaries and a sample is taken there. The physics steps are the same ones in the
  same order, so the run is the run it would have been (checked in tests/test_factory_episodes_twin.py:
  same end state with and without the recorder);
- `robot.command_end_effector`: the last gripper command (the Robot interface has no read-back for it).

A sample at time t_k = k / fps (from attach) reads:
    observation.state      (21) measured: arm joints, gripper driver joints (0 open .. 1 closed), waist
    observation.commanded  (21) the targets in force at t_k (joint targets, gripper commands)
    observation.head_joints (3) measured head joints (not in the G2 vector; constant in a table pick)
    observation.gripper_effort (2) left, right (the robot's effort units, EndEffectorState.effort)
    privileged.item_pose   (7) the item's world pose x y z qw qx qy qz (sim only: for checks, not for a student)
    stage                  the skills' activity string ("pick:reach:can_0", "" between)
    images (optional)      head RGB 200x320, head depth 200x320 uint16 mm, both wrists RGB 264x320 (the
                           sizes abw_to_lerobot.py writes for AgiBot World): the twin's own cameras
                           (sim/sensors.py: mounts, intrinsics, lens), rendered at that size by FastCams
                           (full_render: robot.camera_frame, then downscaled)
and `action[k] = observation.commanded[k + 1]` (the targets the run commanded by the next sample; the last
sample repeats its own). That is the student's contract (roplay.skills.manifest.ActionChunk: q[0] is where the
joints should be one action step from now; run_policy streams a straight line to it over the servo ticks).

Assumes every physics step is real physics (split rehearsals, ROPLAY_REHEARSAL_SPLIT, take steps
kinematically: not supported, the recorder refuses to attach when robot.step_mode is set).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from roplay.factory.episodes.adapter import GRIPPERS, G2Adapter

# dataset key -> (robot camera, (h, w)); sizes as scripts/learn/abw_to_lerobot.py writes AgiBot World
COLOR_CAMS: Dict[str, tuple] = {"observation.images.head": ("head_color", (200, 320)),
                                "observation.images.wrist_left": ("left_wrist_color", (264, 320)),
                                "observation.images.wrist_right": ("right_wrist_color", (264, 320))}
DEPTH_CAMS: Dict[str, tuple] = {"observation.images.head_depth": ("head_depth", (200, 320))}
DEFAULT_FPS = 10  # divides the G2 servo rate (100 Hz: run_policy needs a whole number of ticks per action)
#                   and AgiBot World's 30 Hz (abw_to_lerobot.py --fps 10 keeps every 3rd frame)


class FastCams:
    """The twin's cameras rendered straight at the dataset's size, through the same lens.

    robot.camera_frame renders at the camera's full size (wrists 1280x1056) and resamples through the lens in
    numpy: ~0.3 s a wrist frame on this Mac, ~0.9 s a sample for all four images. Here each camera is rendered
    by a small renderer over the same frustum (the twin's camera as SimCameras set it up: sensor size +
    intrinsics, widened for the lens; a registered depth camera from its colour camera's view) at the dataset's
    scale, then sent through the lens at that scale with cv2.remap (bilinear colour, nearest depth, as
    sim/sensors.py). Clean images only (the rehearsal twin is built with sensor_noise=False). Measured against
    camera_frame + area downscale: mean abs difference 0.5-0.8 grey levels.

    Most of a frame's cost is the shadow passes (3 shadow-casting lights): `shadows=False` renders colour
    ~2.5x faster without them (depth never needs them). Default on: the real images have shadows."""

    def __init__(self, robot, color: Dict[str, tuple], depth: Dict[str, tuple], shadows: bool = True):
        import mujoco

        from roplay.perception.camera import undistort

        self.r, self.shadows = robot, bool(shadows)
        full = robot.cameras  # SimCameras: applies the mount error and the lens widening to the model once
        if full.noise is not None:
            raise RuntimeError("FastCams renders clean images; this twin has sensor noise (use full_render)")
        m = robot.m
        self._r: Dict[tuple, Any] = {}
        self.cams: Dict[str, tuple] = {}
        for name, (h, w) in {**color, **depth}.items():
            is_depth = name in depth
            spec = robot.profile.cameras[name]
            view = full._view_of(name)  # a registered depth camera: its colour camera's view and lens
            vspec = robot.profile.cameras[view]
            Wf, Hf = (int(x) for x in m.cam_resolution[m.camera(view).id])
            wf, hf = vspec.size
            s = w / wf
            if abs(h / hf - s) > 1e-3:
                raise ValueError(f"{name}: {w}x{h} is not {wf}x{hf} scaled")
            Wl, Hl = int(round(Wf * s)), int(round(Hf * s))
            key = (Wl, Hl, is_depth)
            if key not in self._r:
                rr = mujoco.Renderer(m, Hl, Wl)
                if is_depth:
                    rr.enable_depth_rendering()
                self._r[key] = rr
            maps = None
            if vspec.distortion:
                fx, fy, cx, cy = vspec.intrinsics
                px, py = (Wf - wf) / 2, (Hf - hf) / 2
                v, u = np.mgrid[0:h, 0:w].astype(np.float64)
                uf, vf = (u + 0.5) / s - 0.5, (v + 0.5) / s - 0.5  # this pixel's centre at full size
                xy = undistort(np.stack([(uf - cx) / fx, (vf - cy) / fy], axis=-1), vspec.distortion)
                su, sv = fx * xy[..., 0] + cx + px, fy * xy[..., 1] + cy + py  # in the widened full-size render
                maps = (((su + 0.5) * Wl / Wf - 0.5).astype(np.float32), ((sv + 0.5) * Hl / Hf - 0.5).astype(np.float32))
            elif (Wl, Hl) != (w, h):
                raise ValueError(f"{name}: no lens but rendered {Wl}x{Hl}, wanted {w}x{h}")
            self.cams[name] = (key, view, maps, spec.depth_scale_m if is_depth else None)

    def render(self, name: str) -> np.ndarray:
        """uint8 RGB, or uint16 depth in the camera's units (0 = no reading), at the dataset's size."""
        import cv2
        import mujoco

        from roplay.sim.sensors import DEPTH_MAX, DEPTH_MIN

        key, view, maps, scale = self.cams[name]
        rr = self._r[key]
        mujoco.mj_camlight(self.r.m, self.r.d)
        rr.update_scene(self.r.d, camera=view)
        depth = scale is not None
        rr.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = self.shadows and not depth
        img = rr.render()
        if maps is not None:
            img = cv2.remap(img, maps[0], maps[1], cv2.INTER_NEAREST if depth else cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        if depth:
            z = img.astype(np.float64)
            out = np.round(z / scale)
            out[(z < DEPTH_MIN) | (z > DEPTH_MAX)] = 0
            return out.astype(np.uint16)
        return img

    def close(self) -> None:
        for rr in self._r.values():
            rr.close()
        self._r.clear()


def _resize(img: np.ndarray, hw, depth: bool) -> np.ndarray:
    import cv2

    h, w = hw
    if img.shape[:2] == (h, w):
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST if depth else cv2.INTER_AREA)


class EpisodeRecorder:
    def __init__(self, fps: float = DEFAULT_FPS, cameras: bool = True, depth: bool = True,
                 item: Optional[str] = None, full_render: bool = False, shadows: bool = True):
        """full_render: images through robot.camera_frame at full size, then downscaled (slow, ~0.9 s a sample
        here); default: FastCams (same frustum and lens, rendered at the dataset's size). shadows: FastCams'
        colour shadows (off: ~2.5x faster colour, less realistic)."""
        self.fps, self.cameras, self.depth, self.item = float(fps), bool(cameras), bool(depth), item
        self.full_render, self.shadows = bool(full_render), bool(shadows)
        self._fast: Optional[FastCams] = None
        self.r = self.sk = None
        self.ad: Optional[G2Adapter] = None
        self.rows: Dict[str, List[Any]] = {}
        self.render_s = 0.0  # wall time spent rendering + resizing frames
        self.sample_s = 0.0  # wall time spent sampling (incl. rendering)

    # --- the hooks ---
    def attach(self, robot, skills=None) -> "EpisodeRecorder":
        if getattr(robot, "step_mode", None) is not None:
            raise RuntimeError("EpisodeRecorder: a split rehearsal (kinematic steps) is not supported")
        self.r, self.sk = robot, skills
        self.ad = G2Adapter(robot.profile)
        ts = float(robot.m.opt.timestep)
        self.every = max(1, int(round(1.0 / (self.fps * ts))))  # physics steps per sample
        if abs(self.every * ts * self.fps - 1.0) > 1e-6:
            raise ValueError(f"fps {self.fps:g} is not a whole number of {ts:g} s physics steps")
        self._steps = 0
        self._t0 = robot.now()
        self._grip = {g: float(getattr(robot, "ee_cmd", {}).get(g, robot.end_effector_state(g).position[0]))
                      for g in GRIPPERS}
        self._body = None
        if self.item:
            try:
                self._body = robot.m.body(self.item).id
            except KeyError:
                self._body = None
        from roplay.factory.episodes.check import item_poses

        self.world0 = item_poses(robot)  # every item where it stood at the start (the success check's "nothing knocked")
        self._orig_step = robot._step
        self._orig_ee = robot.command_end_effector

        def _step(n: int) -> None:
            n = int(n)
            while n > 0:
                k = min(n, self.every - self._steps % self.every)
                self._orig_step(k)
                self._steps += k
                n -= k
                if self._steps % self.every == 0:
                    self.sample()

        def command_end_effector(name, command):
            self._orig_ee(name, command)
            if name in self._grip:
                self._grip[name] = float(command[0])

        if self.cameras and not self.full_render:
            self._fast = FastCams(robot, dict(COLOR_CAMS.values()), dict(DEPTH_CAMS.values()) if self.depth else {},
                                  shadows=self.shadows)
        robot._step = _step
        robot.command_end_effector = command_end_effector
        self.rows = {k: [] for k in ("timestamp", "observation.state", "observation.commanded",
                                     "observation.head_joints", "observation.gripper_effort",
                                     "privileged.item_pose", "stage")}
        for k in self._image_keys():
            self.rows[k] = []
        self.sample()
        return self

    def detach(self) -> None:
        r = self.r
        if r is None:
            return
        for k in ("_step", "command_end_effector"):
            r.__dict__.pop(k, None)  # the class's own method again
        if self._fast is not None:
            self._fast.close()
            self._fast = None
        self.r = None

    # also usable as a rehearse() `viewer` (attach(robot, skills) + sync()): sampling is done in the step hook
    def sync(self) -> None:
        pass

    def _image_keys(self) -> List[str]:
        keys = list(COLOR_CAMS) if self.cameras else []
        return keys + (list(DEPTH_CAMS) if self.cameras and self.depth else [])

    def sample(self) -> None:
        t_wall = time.perf_counter()
        for k, v in self.observe().items():
            self.rows[k].append(v)
        self.sample_s += time.perf_counter() - t_wall

    def observe(self, images: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """One frame now, in the dataset's keys and per-frame shapes (what `sample` appends, and what the factory
        gate hands a student policy). images: the image keys to render (None: the recorder's own, as recorded;
        [] none). Keys not recorded (cameras off) are rendered on demand by FastCams at the dataset's size."""
        r, ad = self.r, self.ad
        f: Dict[str, Any] = {"timestamp": round(self._steps * float(r.m.opt.timestep), 9),
                             "observation.state": ad.read_state(r)}
        j = dict(zip(ad.joints, r.commanded_positions(ad.joints), strict=True))
        f["observation.commanded"] = ad.to_vector(j, self._grip)
        heads = list(r.profile.groups.get("head", []))
        f["observation.head_joints"] = np.asarray(r.joint_positions(heads), np.float32)
        f["observation.gripper_effort"] = np.asarray([r.end_effector_state(g).effort[0] for g in GRIPPERS],
                                                     np.float32)
        if self._body is not None:
            f["privileged.item_pose"] = np.concatenate([r.d.xpos[self._body], r.d.xquat[self._body]]).astype(np.float32)
        else:
            f["privileged.item_pose"] = np.full(7, np.nan, np.float32)
        f["stage"] = getattr(self.sk, "activity", "") or ""
        keys = self._image_keys() if images is None else list(images)
        if keys:
            t_r = time.perf_counter()
            if self._fast is None and not self.full_render:  # (cameras off: rendered on demand)
                self._fast = FastCams(r, dict(COLOR_CAMS.values()), dict(DEPTH_CAMS.values()), shadows=self.shadows)
            for key in keys:
                depth = key in DEPTH_CAMS
                cam, hw = (DEPTH_CAMS if depth else COLOR_CAMS)[key]
                img = self._fast.render(cam) if self._fast is not None else r.camera_frame(cam).image
                f[key] = _resize(img, hw, depth)
            self.render_s += time.perf_counter() - t_r
        return f

    # --- out ---
    def __len__(self) -> int:
        return len(self.rows.get("timestamp", []))

    def arrays(self) -> Dict[str, np.ndarray]:
        """Per-frame arrays, all of length T (the frame axis first), plus `action` and the stage table:
        `stage_index` (T,) int into `stage_names` (kept as a list in the returned dict)."""
        rows = self.rows
        T = len(rows["timestamp"])
        out: Dict[str, Any] = {"timestamp": np.asarray(rows["timestamp"], np.float32),
                               "frame_index": np.arange(T, dtype=np.int64)}
        for k in ("observation.state", "observation.commanded", "observation.head_joints",
                  "observation.gripper_effort", "privileged.item_pose"):
            out[k] = np.stack(rows[k]).astype(np.float32)
        cmd = out["observation.commanded"]
        out["action"] = np.concatenate([cmd[1:], cmd[-1:]], 0) if T else cmd
        names: List[str] = []
        idx = []
        for s in rows["stage"]:
            if s not in names:
                names.append(s)
            idx.append(names.index(s))
        out["stage_index"] = np.asarray(idx, np.int16)
        out["stage_names"] = names
        for k in self._image_keys():
            out[k] = np.stack(rows[k]) if rows[k] else np.zeros((0,))
        return out
