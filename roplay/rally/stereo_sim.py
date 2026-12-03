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
from pathlib import Path
from typing import Callable, List, Optional

import mujoco
import numpy as np

from roplay.rally.schemas import BallObservation
from roplay.rally.stereo import PinholeCam, StereoRig, StereoTracker, pose, quat_xyzw_to_R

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
        self.ren = mujoco.Renderer(self.m, h, w)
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


class RenderedStereo:
    """Drop-in for the twin's SimBallTracker: frames at `rate_hz` (random phase), rendered, JPEG-encoded,
    then the real StereoTracker. Its observations arrive transport + measured processing after capture."""

    def __init__(self, twin, rig: Optional[StereoRig] = None, rate_hz: float = 30.0, scale: int = 2,
                 transport_s: float = 0.02, quality: int = 85, seed: int = 0, person: bool = True):
        self.rig = rig or sim_rig()
        T = twin.head_pose_table()
        self.renderer = StereoRenderer(twin.scene, self.rig, T, person)
        self.tracker = StereoTracker(self.rig, T, scale=scale, transport_s=transport_s)
        self.period, self.quality = 1.0 / rate_hz, quality
        self.rng = np.random.default_rng(seed)
        self.next_capture: Optional[float] = None
        self.truth: List[tuple] = []  # (stamp, true ball position, observation or None)
        self._ball = twin.scene.ball_pos
        self._t = 0.0

    def capture(self, now: float) -> None:
        if self.next_capture is None:
            self.next_capture = now + self.rng.uniform(0, self.period)
        while now >= self.next_capture:
            t = self.next_capture
            px = (2.0 + 0.3 * np.sin(1.3 * t), 0.2 + 0.4 * np.sin(0.7 * t))  # the person sways
            L, R = self.renderer.render(px)
            p = self._ball()
            obs = self.tracker.submit(t, jpeg(L, self.quality), jpeg(R, self.quality))
            self.truth.append((t, p, obs))
            self.next_capture += self.period

    def poll(self, now: float) -> List[BallObservation]:
        return self.tracker.poll(now)
