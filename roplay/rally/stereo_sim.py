"""Twin test harness for the robot's StereoTracker: the ping-pong scene rendered from two cameras at
the G2's factory head-stereo mounts, JPEG-encoded like the robot's stream, fed through the real tracker.

    rig = sim_rig()                                   # factory mounts + assumed lens (see SIM_K)
    eyes = RenderedStereo(twin, rig)                  # drop-in for twin.tracker (capture / poll)
    twin.tracker = twin.rally.tracker = eyes

What it doesn't render: the robot's own arm (a separate model; the paddle is drawn), motion blur
(the exposure is unknown: `blur_s` averages sub-frames when set), the real lighting and backgrounds.
A person stand-in (skin-coloured capsules) moves at the far end as a distractor.
"""

from __future__ import annotations

import io
import json
from dataclasses import replace
import os
from pathlib import Path
from typing import List, Optional

import mujoco
import numpy as np

from roplay.rally.schemas import BallObservation
from roplay.rally.stereo import StereoRig, StereoTracker

ROOT = Path(__file__).resolve().parents[2]
EXTRINSICS = ROOT / "data" / "robot" / "g2_2026-11-28" / "sensor_extrinsics.json"
# The head stereo's lens isn't read yet (robot day stage 1): an AR0234 1920x1536 pair, assumed
# ~82 x 70 deg (fx = fy = 1100 px), centred, no distortion.
SIM_K = dict(intrinsic=[1100.0, 1100.0, 959.5, 767.5], distortion=[0, 0, 0, 0, 0], size=[1920, 1536])
_R_MJ = np.diag([1.0, -1.0, -1.0])  # OpenCV camera axes -> MuJoCo's (looks down -z, y up)


def sim_rig(k: Optional[dict] = None) -> StereoRig:
    import json

    k = k or SIM_K
    return StereoRig.from_robot({"left": k, "right": k}, json.loads(EXTRINSICS.read_text()))


def _scene_with_cameras(rig: StereoRig, T_head_table: np.ndarray, person: bool) -> mujoco.MjModel:
    from roplay.sim.ping_pong_scene import _mjcf

    xml = _mjcf()
    w, h = rig.left.size
    cams = []
    for name, c in (("stereo_l", rig.left), ("stereo_r", rig.right)):
        T = T_head_table @ c.T_head
        Rm = T[:3, :3] @ _R_MJ
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rm.flatten())
        fovy = np.degrees(2 * np.arctan(h / 2 / c.fy))
        cams.append(f'<camera name="{name}" pos="{T[0, 3]} {T[1, 3]} {T[2, 3]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" fovy="{fovy}"/>')
    skin = 'rgba=".87 .67 .55 1"'
    people = ("" if not person else f"""
    <body name="person" mocap="true" pos="2.0 0.2 0">
      <geom type="capsule" fromto="0 0 -0.76 0 0 0.75" size="0.17" {skin}/>
      <geom type="sphere" pos="0 0 0.9" size="0.11" {skin}/>
      <geom type="capsule" fromto="0 -0.2 0.5 -0.35 -0.3 0.2" size="0.04" {skin}/>
    </body>""")
    xml = xml.replace("  </worldbody>", "    " + "\n    ".join(cams) + people + "\n  </worldbody>")
    xml = xml.replace("<worldbody>", f'<visual><global offwidth="{w}" offheight="{h}"/>'
                                     f'<headlight ambient=".45 .45 .45" diffuse=".6 .6 .6"/></visual>\n  <worldbody>', 1)
    return mujoco.MjModel.from_xml_string(xml)


def jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "JPEG", quality=quality)
    return b.getvalue()


class StereoRenderer:
    """Renders the scene's current state (ball, paddle) from both stereo cameras."""

    def __init__(self, scene, rig: StereoRig, T_head_table: np.ndarray, person: bool = True):
        self.scene, self.rig = scene, rig
        self.m = _scene_with_cameras(rig, T_head_table, person)
        self.d = mujoco.MjData(self.m)
        w, h = rig.left.size
        from roplay.sim import gl

        self.ren = gl.renderer(self.m, h, w)  # (roplay.sim.gl: never a second GL try after a failed one)
        self._person = self.m.body_mocapid[self.m.body("person").id] if person else None

    def render(self, person_xy=None) -> List[np.ndarray]:
        s = self.scene
        self.d.qpos[:] = s.d.qpos
        self.d.mocap_pos[: s.d.mocap_pos.shape[0]] = s.d.mocap_pos
        self.d.mocap_quat[: s.d.mocap_quat.shape[0]] = s.d.mocap_quat
        if self._person is not None and person_xy is not None:
            self.d.mocap_pos[self._person] = [person_xy[0], person_xy[1], 0.0]
        mujoco.mj_forward(self.m, self.d)
        out = []
        for c in ("stereo_l", "stereo_r"):
            self.ren.update_scene(self.d, camera=c)
            out.append(self.ren.render().copy())
        return out


# 12-17 (pp9): the real head stereo's per-sighting noise, in the REAL camera's pixels (robot 1: fx 1014 px, baseline
# 6.04 cm). The rendered twin is cleaner; RenderedStereo(real_noise=True) / ROPLAY_TWIN_REAL_NOISE=1 adds this to its
# sightings. pp9-stamp re-measure (12-16 / 12-17 replays): residuals of incoming flights against a smooth per-segment
# reference WITH a free acceleration (drag / spin absorbed; the old gravity-only reference counted that model error as
# noise), dof-corrected, split along / across the viewing ray with the rig's own geometry (the old numbers also used a
# 10.27 cm baseline). 12-17 (the larger, kept): disparity 1.6 px, 5.6 px across the ray per axis; 12-16: 0.6 / 3.2 px.
# Was 1.3 / 9.0 px in the twin's own pixels: in metres, depth noise +34 %, lateral -33 %. The frame stamps are not a
# source (constant-rate to 0.2 ms).
REAL_NOISE_D_PX = 1.6
REAL_NOISE_LAT_PX = 5.6
REAL_NOISE_F_PX = 1014.0  # the real camera these pixels are in
REAL_NOISE_B_M = 0.0604
# 12-18 (pp10-detect, docs/research/pp_detect_truth.md): the live tracker scored against an offline truth (stereo
# ballistic fits + SAM3) on the 12-16 recordings. ROPLAY_TWIN_REAL_NOISE=2 opts into this model instead (=1 unchanged):
# disparity as above (truth: 1.6 px), lateral 1.7 px per axis (truth: 1.65; the live blob vs SAM's ball centre 1.0 px
# median -- the 5.6 px above came from smooth-path residuals of the 12-17 run), and sightings dropped by range from the
# head where the real tracker found fewer of the truth's in-flight frames than the twin's (real / twin recall by
# range: TRUTH_DROP_BY_RANGE = 1 - real / twin)
TRUTH_LAT_PX = 1.7
TRUTH_DROP_BY_RANGE = ((1.5, 0.14), (2.5, 0.12), (3.5, 0.33), (99.0, 0.37))  # (up to m, drop probability)


# 12-22 (pp-predict): ROPLAY_TWIN_REAL_NOISE=3 -- today's detector (detect4: ROPLAY_BALL_DETECT2=1,multi,still_span,
# bounce_slack; ~98 % in-play recall). Noise from the residuals of 23 real flights' robust physics fits (pp_1215, the
# sightings the predictor kept; roplay.rally.flight_prior, docs/research/pp_1222_pp-predict.md): disparity robust sigma
# 1.2 / 1.6 / 0.9 px at 0-1.5 / 1.5-2.5 / 2.5-3.5 m (D3_PX 1.5), lateral 1.2-1.6 px per axis (L3_PX 1.7, model 2's).
# Against truth pass 2 the same sightings read 2.0-2.4 px, but that truth is itself a no-spin fit off SAM's own
# disparity by 4-5 px (pp_detect_truth.md): an upper bound. 1 % of sightings are 8-15 px of disparity off (a wrong
# right blob: pp-detect4 found 6 such fixes in ~700 in-play sightings). No range drops: detect4's in-play recall (98.7 /
# 99.2 / 96.8 / 91.7 % by range) is at or above the twin tracker's own (99.5 / 88.8 / 81.8 / 88.9 %), so model 2's
# drops (fitted to the old 73 % tracker) would make the twin's eye worse than the robot's.
D3_PX = 1.5
L3_PX = 1.7
OUTLIER3_P = 0.01
OUTLIER3_PX = (8.0, 15.0)


def truth_drop(range_m: float) -> float:
    """TRUTH_DROP_BY_RANGE's drop probability for a sighting this far from the camera."""
    for up_to, p in TRUTH_DROP_BY_RANGE:
        if range_m <= up_to:
            return p
    return TRUTH_DROP_BY_RANGE[-1][1]


def noise_model() -> int:
    """0 off, 1 the 12-17 real-noise model, 2 the 12-18 truth-matched one, 3 the 12-22 detect4-matched one
    (ROPLAY_TWIN_REAL_NOISE)."""
    v = os.environ.get("ROPLAY_TWIN_REAL_NOISE", "0")
    return int(v) if v in ("1", "2", "3") else 0


class RenderedStereo:
    """Drop-in for the twin's SimBallTracker: frames at `rate_hz` (random phase), rendered, JPEG-encoded,
    then the real StereoTracker. Its observations arrive transport + measured processing after capture."""

    def __init__(self, twin, rig: Optional[StereoRig] = None, rate_hz: float = 30.0, scale: int = 2,
                 transport_s: float = 0.02, quality: int = 85, seed: int = 0, person: bool = True,
                 record_dir: Optional[str] = None, detector=None, refine: bool = False,
                 real_noise: Optional[bool] = None):
        """detector / refine: passed to the StereoTracker (None: the colour blobs; ball_net.NetBallDetector:
        the learned eye)."""
        self.rig = rig or sim_rig()
        T = twin.head_pose_table()
        self.renderer = StereoRenderer(twin.scene, self.rig, T, person)
        # sync_s=0.0: both views are rendered from one simulation state (StereoRenderer.render) -- no exposure gap to learn
        self.tracker = StereoTracker(self.rig, T, scale=scale, transport_s=transport_s, detector=detector, refine=refine,
                                     sync_s=0.0)
        self.period, self.quality = 1.0 / rate_hz, quality
        # real_noise (pp9): add the real head stereo's measured noise to the sightings (None: ROPLAY_TWIN_REAL_NOISE=1)
        self.real_noise = os.environ.get("ROPLAY_TWIN_REAL_NOISE") == "1" if real_noise is None else real_noise
        # 12-18 (pp10-detect): ROPLAY_TWIN_REAL_NOISE=2: the truth-matched model (TRUTH_*) -- lateral 1.7 px, range drops
        self.truth_noise = noise_model() == 2 if real_noise is None else False
        self.noise3 = noise_model() == 3 if real_noise is None else False  # 12-22 (pp-predict): D3_PX / L3_PX
        if self.truth_noise or self.noise3:
            self.real_noise = True
        self.noise_rng = np.random.default_rng(seed + 7919)
        self.rng = np.random.default_rng(seed)
        self.next_capture: Optional[float] = None
        self.truth: List[tuple] = []  # (stamp, true ball position, observation or None)
        self._ball = twin.scene.ball_pos
        self._t = 0.0
        self.rec = Path(record_dir) if record_dir else None  # same layout as GdkStereoSource's recordings
        if self.rec:
            self.rec.mkdir(parents=True, exist_ok=True)

    def capture(self, now: float) -> None:
        if self.next_capture is None:
            self.next_capture = now + self.rng.uniform(0, self.period)
        while now >= self.next_capture:
            t = self.next_capture
            px = (2.0 + 0.3 * np.sin(1.3 * t), 0.2 + 0.4 * np.sin(0.7 * t))  # the person sways
            L, R = self.renderer.render(px)
            p = self._ball()
            jl, jr = jpeg(L, self.quality), jpeg(R, self.quality)
            if self.rec:
                n = len(self.truth)
                (self.rec / f"{n:06d}_l.jpg").write_bytes(jl)
                (self.rec / f"{n:06d}_r.jpg").write_bytes(jr)
                with open(self.rec / "index.jsonl", "a") as f:
                    f.write(json.dumps({"n": n, "stamp": t, "truth": [float(v) for v in p]}) + "\n")
            obs = self.tracker.submit(t, jl, jr)
            self.truth.append((t, p, obs))
            self.next_capture += self.period

    def poll(self, now: float) -> List[BallObservation]:
        obs = self.tracker.poll(now)
        if getattr(self, "truth_noise", False):
            obs = [o for o in obs if self.noise_rng.random() >= truth_drop(self._range(o))]
        if self.real_noise:
            obs = [self._noisy(o) for o in obs]
        return obs

    def _range(self, o: BallObservation) -> float:
        T = self.tracker.T_cam_table
        return float(np.linalg.norm(np.asarray(o.pos_table_m) - T[:3, 3]))

    def _noisy(self, o: BallObservation) -> BallObservation:
        """The observation moved by the real head stereo's measured per-sighting noise (REAL_NOISE_*), along / across
        its viewing ray; its covariance as the tracker gave it."""
        T = self.tracker.T_cam_table
        p = T[:3, :3].T @ (np.asarray(o.pos_table_m) - T[:3, 3])
        rng_m = float(np.linalg.norm(p))
        e = p / rng_m
        f, B = REAL_NOISE_F_PX, REAL_NOISE_B_M  # the real camera's metres, whatever the twin rig's lens
        n = self.noise_rng.normal(size=3)
        lat = n - (n @ e) * e
        lat_px = TRUTH_LAT_PX if getattr(self, "truth_noise", False) else REAL_NOISE_LAT_PX
        disp = self.noise_rng.normal() * REAL_NOISE_D_PX
        if getattr(self, "noise3", False):
            lat_px, disp = L3_PX, self.noise_rng.normal() * D3_PX
            if self.noise_rng.random() < OUTLIER3_P:
                disp = self.noise_rng.choice([-1.0, 1.0]) * self.noise_rng.uniform(*OUTLIER3_PX)
        d = lat * rng_m / f * lat_px + e * disp * p[2] * rng_m / (f * B)
        return replace(o, pos_table_m=np.asarray(o.pos_table_m) + T[:3, :3] @ d)


def head_depth_noise(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Active-stereo depth: sigma 1 mm + 2.5 mm per m^2, mm steps, nothing past 4 m (a twin guess;
    stage 1 measures it)."""
    out = z + rng.normal(0, 1, z.shape) * (0.001 + 0.0025 * z * z)
    out[(z <= 0) | (z > 4.0)] = 0
    return np.round(out * 1000).clip(0, 65535).astype(np.uint16)


class HeadDepthRenderer:
    """The head depth camera (as its image arrives: registered to the head colour camera, so that
    camera's mount, intrinsics and lens; the robot's joints) looking at the
    ping-pong scene placed at `table` (p_table = R p_base + t), with a person stand-in. The robot
    itself isn't drawn. extra_xml: more worldbody content (run 3: animated people, roplay.rally.human.HumanMocap:
    pose them on self.m / self.d before render)."""

    def __init__(self, table, joints, seed: int = 0, extra_xml: str = "", table_h: Optional[float] = None,
                 table_rgba: Optional[str] = None):
        """table_h / table_rgba (12-13, the setup step's twin test): a table top table_h m over the floor (the floor
        moves; default the scene's 0.76) and its top's colour ("r g b a"); `table` must carry the matching base
        height (TableFrame.behind_end base_z)."""
        from roplay.rally.head_depth import _robot
        from roplay.sim.ping_pong_scene import _mjcf

        from roplay.perception.camera import image_camera

        R = _robot()
        img = image_camera(R.P, "head_depth")  # registered to colour: rendered on the colour camera's grid
        spec = R.P.cameras[img]
        w, h = spec.size
        fx, fy, cx, cy = spec.intrinsics
        T_base = R.geo.pose(img, joints)
        T_tb = np.eye(4)
        T_tb[:3, :3], T_tb[:3, 3] = table.R, table.t
        T = T_tb @ T_base
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (T[:3, :3] @ _R_MJ).flatten())
        cam = (f'<camera name="depth" pos="{T[0, 3]} {T[1, 3]} {T[2, 3]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" '
               f'resolution="{w} {h}" focalpixel="{fx} {fy}" principalpixel="{(w - 1) / 2 - cx} {(h - 1) / 2 - cy}" '
               f'sensorsize="{w * 1e-6} {h * 1e-6}"/>')  # 1 um pixels, as g2_model (sensors._lens_map widens it)
        skin = 'rgba=".87 .67 .55 1"'
        person = f"""<body name="person" mocap="true" pos="9 9 0">
      <geom type="capsule" fromto="0 0 -0.76 0 0 0.75" size="0.17" {skin}/>
      <geom type="sphere" pos="0 0 0.9" size="0.11" {skin}/>
      <geom type="capsule" fromto="0 0 0.5 -0.4 0 0.2" size="0.04" {skin}/>
    </body>"""
        xml = _mjcf()
        if table_h is not None:
            from roplay.sim.ping_pong_scene import TABLE_H

            xml = xml.replace(f'type="plane" size="4 3 0.1" pos="0 0 {-TABLE_H}"', f'type="plane" size="4 3 0.1" pos="0 0 {-table_h}"')
        if table_rgba is not None:
            xml = xml.replace('pos="0 0 -0.0125" rgba=".05 .2 .45 1"', f'pos="0 0 -0.0125" rgba="{table_rgba}"')
        xml = xml.replace("  </worldbody>", f"    {cam}\n    {person}\n    {extra_xml}\n  </worldbody>")
        xml = xml.replace("<worldbody>", f'<visual><global offwidth="{w}" offheight="{h}"/></visual>\n  <worldbody>', 1)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.lens = None
        if spec.distortion:  # through the colour lens (nearest: depth is never blended across an edge)
            from roplay.sim.sensors import _lens_map

            self.lens = _lens_map(self.m, spec, self.m.camera("depth").id)
            w, h = (int(x) for x in self.m.cam_resolution[self.m.camera("depth").id])
            self.m.vis.global_.offwidth, self.m.vis.global_.offheight = max(w, self.m.vis.global_.offwidth), max(h, self.m.vis.global_.offheight)
        from roplay.sim import gl

        self.ren = gl.renderer(self.m, h, w)
        self.ren.enable_depth_rendering()
        self._p = self.m.body_mocapid[self.m.body("person").id]
        self.rng = np.random.default_rng(seed)

    def set_view(self, table, joints) -> None:
        """12-13: move the depth camera to where the robot's joints put it now (the setup's head looks)."""
        from roplay.rally.head_depth import _robot
        from roplay.perception.camera import image_camera

        R = _robot()
        T_tb = np.eye(4)
        T_tb[:3, :3], T_tb[:3, 3] = table.R, table.t
        T = T_tb @ R.geo.pose(image_camera(R.P, "head_depth"), joints)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (T[:3, :3] @ _R_MJ).flatten())
        cid = self.m.camera("depth").id
        self.m.cam_pos[cid], self.m.cam_quat[cid] = T[:3, 3], q

    def render(self, person_xy=None, ball=None, paddle=None, paddle_R=None) -> np.ndarray:
        """uint16 mm, like the robot's Z16 stream. person_xy: where the stand-in stands (table frame);
        its arm reaches 0.4 m toward the robot."""
        self.d.mocap_pos[self._p] = [person_xy[0], person_xy[1], 0.0] if person_xy is not None else [9, 9, 0]
        jq = self.m.jnt_qposadr[self.m.joint("ball").id]
        self.d.qpos[jq:jq + 3] = ball if ball is not None else [0, 0, -0.5]
        pm = self.m.body_mocapid[self.m.body("paddle").id]
        self.d.mocap_pos[pm] = paddle if paddle is not None else [9, -9, 0]
        if paddle_R is not None:
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.asarray(paddle_R, float).flatten())
            self.d.mocap_quat[pm] = q
        mujoco.mj_forward(self.m, self.d)
        self.ren.update_scene(self.d, camera="depth")
        z = self.ren.render()
        if self.lens is not None:
            z = self.lens(z, nearest=True)
        return head_depth_noise(z.astype(float), self.rng)

    def lidar(self, table, name: str, person_xy=None, sigma: float = 0.02, seed: int = 0) -> np.ndarray:
        """A Mid-360 sweep (base_link points) from the profile's mount: 1 deg x 2 deg rays over its
        vertical field, range noise `sigma`. The scene as last rendered (call render first), without
        the robot's own body."""
        from roplay.perception.lidar import mount_transform

        from roplay.rally.head_depth import _robot

        P = _robot().P
        if person_xy is not None:
            self.d.mocap_pos[self._p] = [person_xy[0], person_xy[1], 0.0]
            mujoco.mj_forward(self.m, self.d)
        T_bs = mount_transform(P, name)
        T_tb = np.eye(4)
        T_tb[:3, :3], T_tb[:3, 3] = table.R, table.t
        T = T_tb @ T_bs  # sensor -> table (the scene's frame)
        lo, hi = P.lidars[name].v_fov_deg
        az, el = np.meshgrid(np.radians(np.arange(0, 360, 1.0)), np.radians(np.arange(lo, hi, 2.0)))
        d_s = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3)
        d_t = d_s @ T[:3, :3].T
        n = len(d_t)
        gid, dist = np.zeros(n, np.int32), np.zeros(n)
        mujoco.mj_multiRay(self.m, self.d, T[:3, 3].copy(), d_t.flatten(), None, 1, -1, gid, dist, None, n, 40.0)
        ok = (gid >= 0) & (dist > 0.1)
        rng = np.random.default_rng(seed)
        r = dist[ok] + rng.normal(0, sigma, ok.sum())
        p_s = d_s[ok] * r[:, None]
        return p_s @ T_bs[:3, :3].T + T_bs[:3, 3]
