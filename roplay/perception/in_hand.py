"""Is something in the hand? Asked of the head depth camera after a lift, when the fingers can't tell.

The OmniPicker reports holding only by stalling wider than commanded; a soft or barely-pinched item
(the top of a sock bundle, robot 2026-12-01) never stalls them, so the grab reads as a miss although
the item is in the hand. The camera settles it:

1. the robot's own body is rendered by the twin from the head camera at the measured joints, and
   every pixel where the robot is at (or in front of) the measured depth is dropped;
2. what's left is put in base_link; points in a small column just around and under the TCP, above
   the table, are the held item (nothing else should be up there right after a lift).
"""

from typing import Dict, Mapping, Optional, Sequence

import mujoco
import numpy as np
from scipy import ndimage

from roplay.embodiment import EmbodimentProfile
from roplay.perception.camera import CameraGeometry, depth_points
from roplay.perception.lidar import base_link_height
from roplay.robot.interface import CameraFrame

ROBOT_DEPTH_MM = 15  # twin robot at most this far behind the measured depth = it is the robot. Tight
#                     (see_table uses 80): a held item sits right against the fingers, within cm of them
DILATE_PX = 1  # grow the robot mask by a pixel only: the item hangs right against the fingers, and
#                more swallows it (a 4 x 6 cm block under the hand: 67 points at 1 px, 17 at 3)
MARGIN_M = 0.02  # the column: the item's half footprint + this around the TCP, its height + this below
MIN_POINTS = 25  # a held 5 cm item: tens to hundreds of points. Errs toward 'held': a false 'held'
#                 carries nothing to the bin (harmless); a false miss drops the item. Tune on saved frames


class InHand:
    def __init__(self, profile: EmbodimentProfile, camera: str = "head_depth"):
        from roplay.sim.g2_model import load_model
        from roplay.sim.sensors import SimCameras

        self.P, self.camera = profile, camera
        self.m = load_model().compile()  # robot only: no scene, so only the robot is rendered
        self.d = mujoco.MjData(self.m)
        self.cams = SimCameras(self.m, self.d, profile, None, np.random.default_rng(0))
        self.geo = CameraGeometry(profile, self.m)
        self.hb = base_link_height(self.m, profile)

    def _set(self, joints: Mapping[str, float], widths: Optional[Mapping[str, float]] = None) -> None:
        """Arm/body/head joints, and each gripper at its measured width (end effector -> m): the
        fingers must be drawn where they really are, or the real ones show up as 'something'."""
        from roplay.motion.stance import set_gripper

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
        self._set(joints, widths)
        twin = self.cams.render(self.camera).astype(float)
        real = depth_mm.astype(float)
        robot = (twin > 0) & ((real == 0) | (twin <= real + ROBOT_DEPTH_MM))
        robot = ndimage.binary_dilation(robot, iterations=DILATE_PX)
        d2 = depth_mm.copy()
        d2[robot] = 0
        c = self.P.cameras[self.camera]
        f = CameraFrame(self.camera, 0, d2, tuple(c.intrinsics), depth_scale_m=0.001, joints=dict(joints))
        pts = depth_points(f, self.geo.pose(self.camera, joints), stride=1, max_range=2.5)
        t = np.asarray(tcp if tcp is not None else self.tcp_base(arm), float)
        r = max(extents[0], extents[1]) / 2 + MARGIN_M
        z_lo = t[2] - extents[2] - MARGIN_M
        if table_height is not None:
            z_lo = max(z_lo, table_height - self.hb + 0.01)
        sel = (np.hypot(pts[:, 0] - t[0], pts[:, 1] - t[1]) < r) & (pts[:, 2] > z_lo) & (pts[:, 2] < t[2] + MARGIN_M)
        n = int(sel.sum())
        return {"held": n >= MIN_POINTS, "points": n, "tcp": [round(float(v), 3) for v in t],
                "radius_m": round(r, 3), "robot_masked": round(float(robot.mean()), 3)}
