"""Sim cameras and LiDARs with the flaws of the real ones.

The twin renders the head color and depth cameras at the measured intrinsics and mounts, then
spoils the images the way the real sensors do, using the scene's random draws (`SensorNoise`):

- Mount error: the rendered camera module sits a few mm / a few tenths of a degree away from the
  profile's mount (the brain's FK uses the profile, so it sees the error, like on the robot).
- Depth (Z16, mm): noise growing with distance squared, readings lost at depth jumps (the
  projector / second view can't see behind an edge), small blobs of missing pixels, nothing
  closer than DEPTH_MIN or farther than DEPTH_MAX.
- Color: scene-wide brightness and tint, a little exposure flicker per frame, pixel noise.

Lights and floor colour already change per scene. Not modelled yet: the color lens distortion
(coefficients not recorded), JPEG artefacts, motion blur, the wrist camera (rotation not
measured), rolling capture time (a frame shows the world at the moment it is asked for).

LiDAR (`SimLidars`): each sweep casts the profile's points-per-scan rays in random directions
inside the field of view (the Livox pattern never repeats, so over time it covers the whole FOV),
range noise per point, nothing nearer/farther than the range limits, and the unit mounted a little
off its profile spot (drawn per scene). Its own chassis is not seen; the torso, wheels and arms
are, as on the robot (perception filters them). A sweep is taken at one instant (the real one
spreads over 100 ms, which smears points while driving).

    python -m roplay.sim.sensors --png out/ [--seed 0 --station fries]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile
from roplay.sim.scene import SensorNoise

DEPTH_MIN = 0.15  # m, closer reads 0 (guess; check with the real camera)
DEPTH_MAX = 6.0  # m
EDGE_JUMP = 0.04  # relative depth jump between neighbours that counts as an edge
EDGE_DROP = 0.6  # chance an edge pixel reads 0
HOLE_BLOB = 10  # px, rough size of the missing-pixel blobs
COLOR_SIGMA = 2.0  # 8-bit pixel noise
EXPOSURE_FLICKER = 0.02  # per-frame brightness change (fraction)
TINT_SIGMA = 0.03  # per-scene white balance error per channel


def _euler_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


_FLIP = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera axes <-> OpenCV optical axes


def _cam_T(m: mujoco.MjModel, c: int) -> np.ndarray:
    """4x4 optical frame -> parent body for model camera c."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.cam_quat[c])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.reshape(3, 3) @ _FLIP, m.cam_pos[c]
    return T


def apply_mount_error(m: mujoco.MjModel, profile: EmbodimentProfile, pos_err, rot_err) -> None:
    """Move each camera module (a camera mounted on a link + the cameras mounted on it) by the
    same rigid error, given in the module's optical frame. Edits the model in place."""
    E = np.eye(4)
    E[:3, :3], E[:3, 3] = _euler_mat(*rot_err), pos_err
    for name, cam in profile.cameras.items():
        root = name
        while profile.cameras[root].mount.parent in profile.cameras:
            root = profile.cameras[root].mount.parent
        try:
            c, r = m.camera(name).id, m.camera(root).id
        except KeyError:
            continue  # not in the twin (e.g. wrist camera)
        Tr = _cam_T(m, r)
        T = Tr @ E @ np.linalg.inv(Tr) @ _cam_T(m, c)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (T[:3, :3] @ _FLIP).reshape(-1))
        m.cam_pos[c], m.cam_quat[c] = T[:3, 3], q
    # cam_* edits all run before the next render; nothing else depends on them


def _smooth_field(h: int, w: int, cell: int, rng: np.random.Generator) -> np.ndarray:
    """Random field that varies over ~`cell` pixels (coarse noise, bilinear upsampled)."""
    g = rng.normal(size=(h // cell + 2, w // cell + 2))
    ys, xs = np.arange(h) / cell, np.arange(w) / cell
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    a, b = g[y0][:, x0], g[y0][:, x0 + 1]
    c, d = g[y0 + 1][:, x0], g[y0 + 1][:, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def noisy_depth(z: np.ndarray, noise: SensorNoise, rng: np.random.Generator, scale: float) -> np.ndarray:
    """Clean metric z-depth -> uint16 depth image as the real camera returns it (0 = no reading)."""
    z = z.astype(np.float64)
    h, w = z.shape
    bad = (z < DEPTH_MIN) | (z > DEPTH_MAX)
    # readings lost at depth jumps (both sides of the jump, by chance)
    jump = np.zeros_like(bad)
    dx = np.abs(np.diff(z, axis=1)) > EDGE_JUMP * np.minimum(z[:, 1:], z[:, :-1])
    dy = np.abs(np.diff(z, axis=0)) > EDGE_JUMP * np.minimum(z[1:], z[:-1])
    jump[:, 1:] |= dx
    jump[:, :-1] |= dx
    jump[1:] |= dy
    jump[:-1] |= dy
    bad |= jump & (rng.random(z.shape) < EDGE_DROP)
    # irregular blobs of missing pixels: a smooth random field, its lowest `depth_hole_frac` dropped
    if noise.depth_hole_frac > 0:
        field = _smooth_field(h, w, HOLE_BLOB, rng)
        bad |= field < np.quantile(field, noise.depth_hole_frac)
    zn = z + rng.normal(0.0, 1.0, z.shape) * noise.depth_sigma_at_1m * z * z
    out = np.round(zn / scale)
    out[bad | (out <= 0)] = 0
    return np.clip(out, 0, 65535).astype(np.uint16)


def noisy_color(rgb: np.ndarray, gain: float, tint: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    g = gain * (1.0 + rng.normal(0.0, EXPOSURE_FLICKER)) * tint
    img = rgb.astype(np.float64) * g + rng.normal(0.0, COLOR_SIGMA, rgb.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


class SimCameras:
    """Renders the profile's cameras that exist in the model, with the scene's sensor flaws.
    `noise=None` renders clean images (no mount error either)."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, profile: EmbodimentProfile,
                 noise: Optional[SensorNoise], rng: np.random.Generator):
        self.m, self.d, self.profile, self.noise, self.rng = m, d, profile, noise, rng
        self.names = []
        for n in profile.cameras:
            try:
                m.camera(n)
            except KeyError:
                continue
            self.names.append(n)
        if noise is not None:
            apply_mount_error(m, profile, noise.cam_pos_err, noise.cam_rot_err)
            self.tint = 1.0 + rng.normal(0.0, TINT_SIGMA, 3)
        w = max(profile.cameras[n].size[0] for n in self.names)
        h = max(profile.cameras[n].size[1] for n in self.names)
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, w)
        m.vis.global_.offheight = max(m.vis.global_.offheight, h)
        self._r: Dict[tuple, mujoco.Renderer] = {}

    def _renderer(self, w: int, h: int, depth: bool) -> mujoco.Renderer:
        key = (w, h, depth)
        if key not in self._r:
            r = mujoco.Renderer(self.m, h, w)
            if depth:
                r.enable_depth_rendering()
            self._r[key] = r
        return self._r[key]

    def render(self, name: str) -> np.ndarray:
        """Image of camera `name` right now (uint8 RGB or uint16 depth)."""
        if name not in self.names:
            raise KeyError(f"camera {name!r} not in the twin (have {self.names})")
        spec = self.profile.cameras[name]
        w, h = spec.size
        depth = spec.depth_scale_m is not None
        r = self._renderer(w, h, depth)
        mujoco.mj_camlight(self.m, self.d)  # camera poses (the mount error edits the model)
        r.update_scene(self.d, camera=name)
        img = r.render()
        if depth:
            if self.noise is None:
                z = img.astype(np.float64)
                out = np.round(z / spec.depth_scale_m)
                out[(z < DEPTH_MIN) | (z > DEPTH_MAX)] = 0
                return out.astype(np.uint16)
            return noisy_depth(img, self.noise, self.rng, spec.depth_scale_m)
        if self.noise is None:
            return img.copy()
        return noisy_color(img, self.noise.rgb_gain, self.tint, self.rng)

    def close(self) -> None:
        for r in self._r.values():
            r.close()
        self._r.clear()


LIDAR_POS_ERR = 0.005  # m, per-axis sigma of the mount error
LIDAR_ROT_ERR = 0.005  # rad


class SimLidars:
    """Ray-cast LiDARs on the base. `noise=False`: exact ranges, exact mounts."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, profile: EmbodimentProfile,
                 rng: np.random.Generator, noise: bool = True):
        from roplay.perception.camera import quat_xyzw_to_mat

        self.m, self.d, self.profile, self.rng, self.noise = m, d, profile, rng, noise
        self.mount: Dict[str, np.ndarray] = {}  # sensor -> parent link, as built (with error)
        for name, spec in profile.lidars.items():
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = quat_xyzw_to_mat(spec.mount.q or (0, 0, 0, 1)), spec.mount.t
            if noise:
                E = np.eye(4)
                E[:3, :3] = _euler_mat(*rng.normal(0, LIDAR_ROT_ERR, 3))
                E[:3, 3] = rng.normal(0, LIDAR_POS_ERR, 3)
                T = T @ E
            self.mount[name] = T

    def scan(self, name: str) -> np.ndarray:
        """Nx3 float32 points in the sensor frame, right now."""
        spec = self.profile.lidars[name]
        m, d = self.m, self.d
        b = m.body(spec.mount.parent).id
        R_b, p_b = d.xmat[b].reshape(3, 3), d.xpos[b]
        T = self.mount[name]
        R, p = R_b @ T[:3, :3], p_b + R_b @ T[:3, 3]
        n = spec.points_per_scan
        az = np.radians(self.rng.uniform(*spec.h_fov_deg, n))
        el = np.radians(self.rng.uniform(*spec.v_fov_deg, n))
        v = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
        gid = np.zeros(n, np.int32)
        dist = np.zeros(n)
        root = m.body(self.profile.base_frame).id  # the chassis the sensor sits in
        mujoco.mj_multiRay(m, d, p, (v @ R.T).reshape(-1), None, True, root, gid, dist, None, n,
                           spec.range_m[1])
        ok = (gid >= 0) & (dist >= spec.range_m[0]) & (dist <= spec.range_m[1])  # by the true range
        if self.noise:
            dist = dist + self.rng.normal(0.0, spec.range_sigma_m, n)
        return (v[ok] * dist[ok, None]).astype(np.float32)


def depth_png(depth: np.ndarray, near: float = 0.3, far: float = 3.0, scale: float = 0.001) -> np.ndarray:
    """Depth -> RGB for looking at: near = warm, far = cool, no reading = black."""
    z = depth.astype(np.float64) * scale
    t = np.clip((z - near) / (far - near), 0, 1)
    rgb = np.stack([1 - t, 1 - np.abs(2 * t - 1), t], axis=-1)
    rgb[depth == 0] = 0
    return (rgb * 255).astype(np.uint8)


def scan_png(robot, scan, size: int = 600, span: float = 4.0) -> np.ndarray:
    """Top view of one sweep in the map frame (robot in the middle, x right, y up): low points
    (0.05-0.6 m, what blocks the base) red, the rest grey, the robot's footprint drawn."""
    from roplay.perception.lidar import scan_to_base
    from roplay.perception.camera import base_to_map

    base_z = float(robot.d.body(robot.profile.base_frame).xpos[2])
    pb = scan_to_base(scan, robot.profile)
    pm = base_to_map(pb, scan.base_pose, base_z)
    img = np.full((size, size, 3), 255, np.uint8)
    cx, cy = scan.base_pose[:2]
    px = ((pm[:, 0] - cx) / span + 0.5) * size
    py = (0.5 - (pm[:, 1] - cy) / span) * size
    ok = (px >= 0) & (px < size) & (py >= 0) & (py < size)
    low = (pm[:, 2] > 0.05) & (pm[:, 2] < 0.6)
    for sel, col in ((ok & ~low, (170, 170, 170)), (ok & low, (220, 30, 30))):
        img[py[sel].astype(int), px[sel].astype(int)] = col
    img[size // 2 - 2:size // 2 + 3, size // 2 - 2:size // 2 + 3] = (0, 0, 255)
    return img


def main():
    from roplay.sim.robot import SimRobot
    from roplay.sim.view import _save_png

    ap = argparse.ArgumentParser()
    ap.add_argument("--png", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--venue", default="demo_booth")
    ap.add_argument("--station", default=None, help="drive there first (default: stay at the counter)")
    args = ap.parse_args()
    args.png.mkdir(parents=True, exist_ok=True)
    r = SimRobot(args.seed, args.venue, start="counter")
    if args.station:
        r.go_to_station(args.station)
    for name in r.profile.lidars:
        sc = r.lidar_scan(name)
        p = args.png / f"{name}.png"
        _save_png(p, scan_png(r, sc))
        print(f"{p}  {len(sc.points)} points")
    for name in r.cameras.names:
        f = r.camera_frame(name)
        p = args.png / f"{name}.png"
        if f.is_depth:
            _save_png(p, depth_png(f.image, scale=f.depth_scale_m))
            valid = float((f.image > 0).mean())
            print(f"{p}  valid depth {valid:.0%}")
        else:
            _save_png(p, f.image)
            print(p)


if __name__ == "__main__":
    main()
