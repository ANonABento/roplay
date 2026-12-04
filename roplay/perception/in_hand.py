"""Is something in the hand? Asked of the head depth camera after a lift, when the fingers can't tell.

The OmniPicker reports holding only by stalling wider than commanded; a soft or barely-pinched item
(the top of a sock bundle, robot 2026-12-01) never stalls them, so the grab reads as a miss although
the item is in the hand. The camera settles it:

1. the head depth image is read as the profile says (registered to the colour camera: its pose,
   intrinsics and lens -- `camera.depth_reading`), without the flying pixels at depth jumps;
2. the points in a small column just around and under the TCP, above the table, are the candidates;
3. the robot's own body is cut out of them in 3-D by the self-filter built from the robot model at
   the measured joints (`eyes/self_filter.py`), with a tight pad on the fingers (the item sits right
   against them) and the usual one elsewhere; fingers at their measured width when given, else swept
   over their range. What is left is the held item (nothing else should be up there after a lift).

Checked on the saved real looks (empty grippers, 12-03/04): 0-few points in the column, where the
old check (the twin's robot rendered from the depth sensor, 15 mm margin) found 160-347 on every one.
"""

import re
from typing import Dict, Mapping, Optional, Sequence

import mujoco
import numpy as np

from roplay.embodiment import EmbodimentProfile
from roplay.perception.camera import CameraGeometry, depth_reading
from roplay.perception.lidar import base_link_height

FINGER_PAD = 0.012  # m around the finger / gripper bodies: depth noise (~5 mm) + the registered reading's
#                     camera error (~7 mm rms on the arms). Tight: a held item sits right against the fingers
FINGER_BODIES = r"^gripper_[lr]_(inner|outer|base)_link\d*$"
MARGIN_M = 0.02  # the column: the item's half footprint + this around the TCP, its height + this below
MIN_POINTS = 25  # a held 5 cm item: tens to hundreds of points. Errs toward 'held': a false 'held'
#                 carries nothing to the bin (harmless); a false miss drops the item. Tune on saved frames
FLY_JUMP = 0.03  # m: depth pixels on a jump this big (+2 % of range) are mixed edge readings (eyes' flying_pixels)


class InHand:
    def __init__(self, profile: EmbodimentProfile, camera: str = "head_depth"):
        from roplay.perception.eyes.self_filter import PAD, SelfFilter
        from roplay.sim.g2_model import load_model

        self.P, self.camera = profile, camera
        self.m = load_model().compile()  # robot only: no scene
        self.d = mujoco.MjData(self.m)
        self.geo = CameraGeometry(profile, self.m)
        self.hb = base_link_height(self.m, profile)
        rx = re.compile(FINGER_BODIES)
        self.sf = SelfFilter.for_model(self.m, body_pad=lambda n: FINGER_PAD if rx.match(n) else
                                       (0.06 if n.startswith("gripper_") and n.endswith("camera_link") else PAD), key="in_hand")
        self._cams = None

    @property
    def cams(self):
        """The twin's cameras on this robot-only model (tests paint a 'real' frame with them)."""
        if self._cams is None:
            from roplay.sim.sensors import SimCameras

            self._cams = SimCameras(self.m, self.d, self.P, None, np.random.default_rng(0))
        return self._cams

    def _joints(self, joints: Mapping[str, float], widths: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
        """The joints with each gripper's driver at its measured width (end effector -> m)."""
        out = dict(joints)
        for ee, w in (widths or {}).items():
            spec = self.P.end_effectors[ee]
            out[spec.joint] = float(spec.command_for_width(w))
        return out

    def _set(self, joints: Mapping[str, float], widths: Optional[Mapping[str, float]] = None) -> None:
        """The model at these joints (grippers at their widths), for tcp_base and the twin's cameras."""
        from roplay.motion.stance import set_gripper

        self.d.qpos[:] = self.m.qpos0
        for n, v in joints.items():
            try:
                self.d.qpos[self.m.jnt_qposadr[self.m.joint(n).id]] = v
            except KeyError:
                pass
        for ee, w in (widths or {}).items():
            set_gripper(self.m, self.d.qpos, self.P, ee, w)
        mujoco.mj_kinematics(self.m, self.d)

    def tcp_base(self, arm: str) -> np.ndarray:
        """The arm's TCP in base_link (model at the joints last set)."""
        ee = self.P.arms[arm].end_effector
        b = self.d.body(self.P.base_frame)
        return (self.d.site(f"{ee}_tcp").xpos - b.xpos) @ b.xmat.reshape(3, 3)

    def check(self, depth_mm: np.ndarray, joints: Mapping[str, float], arm: str, extents: Sequence[float],
              table_height: Optional[float] = None, tcp: Optional[np.ndarray] = None,
              widths: Optional[Mapping[str, float]] = None) -> Dict:
        """depth_mm: the head depth frame (uint16 mm) taken at `joints`. extents: the item's x / y / z
        size (m). table_height: above the floor, to ignore the table. tcp: base_link point to look
        under (default: the arm's TCP at these joints). widths: measured gripper widths (end
        effector -> m). Returns held, the point count and the column."""
        from roplay.perception.eyes.scene import flying_pixels

        self._set(joints, widths)
        rd = depth_reading(self.P, self.geo, self.camera, joints)
        ok = ~flying_pixels(depth_mm.astype(float) * rd.scale, FLY_JUMP)
        pts, _ = rd.points(depth_mm, ok, max_range=2.5)
        t = np.asarray(tcp if tcp is not None else self.tcp_base(arm), float)
        r = max(extents[0], extents[1]) / 2 + MARGIN_M
        z_lo = t[2] - extents[2] - MARGIN_M
        if table_height is not None:
            z_lo = max(z_lo, table_height - self.hb + 0.01)
        sel = np.flatnonzero((np.hypot(pts[:, 0] - t[0], pts[:, 1] - t[1]) < r) & (pts[:, 2] > z_lo)
                             & (pts[:, 2] < t[2] + MARGIN_M))
        col = pts[sel] + [0.0, 0.0, self.hb]  # the self-filter's floor frame
        robot = self.sf.mask(col, self._joints(joints, widths)) if len(col) else np.zeros(0, bool)
        n = int((~robot).sum())
        return {"held": n >= MIN_POINTS, "points": n, "column_points": int(len(sel)), "robot_points": int(robot.sum()),
                "tcp": [round(float(v), 3) for v in t], "radius_m": round(r, 3), "reading": "registered" if rd.registered else "sensor"}
