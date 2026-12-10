"""The speed class a gesture tape is timed under: a named option of the gesture job, every number from the robot's
own data. TWIN ONLY above "near": nothing here changes the profile file or any cap a real robot reads.

    near       today's caps for a robot with people near (the default): the profile's NEAR joint cap x the planners'
               share, the NEAR acceleration, the NEAR link-point speed
    transit / approach / contact
               one of the profile's speed classes (`speed_classes`: joint speed and acceleration), with the
               link-point limit the profile sets for a session that runs the class speeds with a person near
               (`speed_caps.operator_link_speed_m_s`). transit is the profile's free-space class: "standard speed"
    vendor     the vendor's rated joint speeds: the `velocity` of each joint's <limit> in the robot's URDF
               (third_party/genie_sim_robot_model, G2 crs arm and body xacro), per joint. The URDF rates no
               acceleration and no link speed, so neither is limited: what the tape reaches is reported

`caps(profile, name, joints)` gives the roplay.factory.gesture.timing.Caps; `twin_profile(profile, caps)` an
in-memory copy of the profile whose enforced caps are that class's, for a twin that replays such a tape (as
roplay.rally.twin does for its what-ifs: `control.twin_vel_override` marks it, the profile loader and RealG2 refuse
a marked profile, and a profile file is never written). A tape records its class and what it reaches
(`GestureParams.speed`); the skill does not play it on a robot that enforces less (roplay.factory.gesture.skill).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.factory.gesture.timing import Caps, caps_of

NEAR, VENDOR = "near", "vendor"
VENDOR_FILES = ("G2.arm.crs.urdf.xacro", "G2.body.urdf.xacro")  # under <robot model>/robots/genie/g2/xacro
_JOINT = re.compile(r'<joint\s+name="([^"]+)"')
_VEL = re.compile(r'velocity="([0-9.eE+-]+)"')


def names(profile) -> List[str]:
    from roplay.embodiment.profile import SPEED_CLASSES

    return [NEAR, *(SPEED_CLASSES if profile.speed_classes is not None else ()), VENDOR]


def vendor_joint_speeds(files: Optional[Sequence[Path]] = None) -> Dict[str, float]:
    """{joint: rated speed rad/s} read from the vendor's URDF xacro: each <joint name=...>'s <limit velocity=...>."""
    if files is None:
        from roplay.sim.g2_model import G2_SRC

        files = [G2_SRC / "xacro" / f for f in VENDOR_FILES]
    out: Dict[str, float] = {}
    for f in files:
        joint = None
        for line in Path(f).read_text().splitlines():
            if m := _JOINT.search(line):
                joint = m.group(1)
            if (v := _VEL.search(line)) and joint is not None:
                out.setdefault(joint, float(v.group(1)))
                joint = None
    return out


def caps(profile, name: str, joints: Sequence[str]) -> Tuple[Caps, Dict[str, Any]]:
    """(the caps of speed class `name` for a tape of `joints`, where each number comes from)."""
    from roplay.embodiment.profile import SPEED_CLASSES
    from roplay.motion.ik import _vel_margin
    from roplay.robot.speed_cap import LINK_SHARE

    dt = 1.0 / float(profile.control.joint_servo_rate_hz)
    if name == NEAR:
        c = caps_of(profile)
        return c, {"class": NEAR, "joint_speed": "control.max_joint_vel_rad_s x the planners' share",
                   "acc": "speed_classes.near_accel_rad_s2", "link": "speed_caps.near_link_speed_m_s x the planners' share"}
    if name in SPEED_CLASSES and profile.speed_classes is not None:
        k = profile.speed_classes.get(name)
        link = profile.speed_caps.operator_link_speed_m_s
        return (Caps(float(k.vel_rad_s) * _vel_margin(), float(k.accel_rad_s2), None if not link else LINK_SHARE * float(link),
                     float(k.vel_rad_s), dt),
                {"class": name, "joint_speed": f"speed_classes.{name}.vel_rad_s x the planners' share",
                 "acc": f"speed_classes.{name}.accel_rad_s2", "link": "speed_caps.operator_link_speed_m_s x the planners' share"})
    if name == VENDOR:
        rated = vendor_joint_speeds()
        if miss := [j for j in joints if j not in rated]:
            raise ValueError(f"the vendor's URDF rates no speed for {', '.join(miss)}")
        vel = np.array([rated[j] for j in joints], float)
        return (Caps(vel * _vel_margin(), None, None, float(vel.max()), dt),
                {"class": VENDOR, "joint_speed": "the URDF's <limit velocity> per joint x the planners' share",
                 "acc": "none rated in the URDF: not limited", "link": "none rated: not limited",
                 "rated_rad_s": {j: rated[j] for j in joints}})
    raise ValueError(f"unknown speed class {name!r} (classes: {', '.join(names(profile))})")


def twin_profile(profile, c: Caps, name: str):
    """A copy of `profile`, in memory only, that enforces speed class `name`'s caps instead of the NEAR ones: for
    the twin that replays a tape timed under it (module doc). `near`: the profile itself."""
    if name == NEAR:
        return profile
    top = float(c.cap)
    # (always marked, also under the hard ceiling: RealG2 and the profile loader refuse a marked profile, so this
    # copy can only ever drive a twin)
    control = {"max_joint_vel_rad_s": top, "max_joint_vel_clear_rad_s": top, "twin_vel_override": top}
    speed_caps = profile.speed_caps.model_copy(update={"near_link_speed_m_s": None if not c.link else float(
        profile.speed_caps.operator_link_speed_m_s)})
    update: Dict[str, Any] = {"control": profile.control.model_copy(update=control), "speed_caps": speed_caps}
    if profile.speed_classes is not None and c.acc:
        update["speed_classes"] = profile.speed_classes.model_copy(update={"near_accel_rad_s2": float(c.acc)})
    return profile.model_copy(update=update)
