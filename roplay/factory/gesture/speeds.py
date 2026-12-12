"""The speed class a gesture tape is timed under: a named option of the gesture job, every number from the robot's
own data. TWIN ONLY above "near": nothing here changes the profile file or any cap a real robot reads.

    near       today's caps for a robot with people near (the default): the profile's NEAR joint cap x the planners'
               share, the NEAR acceleration, the NEAR link-point speed
    transit / approach / contact
               one of the profile's speed classes (`speed_classes`: joint speed and acceleration), with the
               link-point limit the profile sets for a session that runs the class speeds with a person near
               (`speed_caps.operator_link_speed_m_s`). transit is the profile's free-space class: "standard speed"
    envelope   operator-mode gestures: the vendor gesture envelope (the profile's `gesture_envelope`: per part, the
               speed and acceleration the robot maker's motions allow), each joint at its part's numbers, never
               above the evidence ceiling (roplay.embodiment.profile.speed_ceiling) nor the operator mode's joint cap
               (speed_policy.session_top); link points under the operator mode's limit (operator_link_speed_m_s).
               Kept apart from the planners' classes and from NEAR
    vendor_limits
               operator-mode gestures with the vendor's own safety on (user 12-12, "match the vendor"): each joint at
               the maker's planning speed and acceleration (profile.vendor_joint_limits: the envelope's per-joint
               numbers, an arm joint also under the firmware's 7.33), nothing else -- no evidence ceiling, no operator
               joint cap, no link-point limit. The robot plays such a tape only when its session is operator mode AND
               the vendor's contact detection reads back on (roplay.runtime.g2.gesture_player.vendor_use); else it
               falls back to the envelope class's caps and says why
    vendor     the vendor's rated joint speeds: the `velocity` of each joint's <limit> in the robot's URDF
               (third_party/genie_sim_robot_model, G2 crs arm and body xacro), per joint. The URDF rates no
               acceleration and no link speed, so neither is limited: what the tape reaches is reported

    a speed  one joint speed in rad/s (the console's speed slider, up to the code's hard ceiling): `caps_at`. The
               acceleration and link-point limits follow it by one rule from the profile's own numbers
               (`rule_points`: linear between the NEAR point and the transit point, held flat beyond them)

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

from roplay.factory.gesture.timing import Caps, acc_of, caps_of

NEAR, VENDOR, ENVELOPE, VENDOR_LIMITS = "near", "vendor", "envelope", "vendor_limits"
SPEED_KEY = "speed_rad_s"  # in a tape's `speed`: it was timed at this one joint speed (`caps_at`), not a class
# the share of a twin joint's force-limited top speed a tape may ask (`track_limits`): the rest of the force is left to
# accelerate and to hold against the arms' reaction (stated, as the planners keep 0.95 of a cap; lower because at the
# ceiling the joint has no force left at all)
TRACK_SHARE = 0.9
VENDOR_FILES = ("G2.arm.crs.urdf.xacro", "G2.body.urdf.xacro")  # under <robot model>/robots/genie/g2/xacro
_JOINT = re.compile(r'<joint\s+name="([^"]+)"')
_VEL = re.compile(r'velocity="([0-9.eE+-]+)"')


def names(profile) -> List[str]:
    from roplay.embodiment.profile import SPEED_CLASSES

    return [NEAR, *(SPEED_CLASSES if profile.speed_classes is not None else ()),
            *((ENVELOPE, VENDOR_LIMITS) if profile.gesture_envelope is not None else ()), VENDOR]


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
    if name == ENVELOPE:
        return envelope_caps(profile, joints)
    if name == VENDOR_LIMITS:
        return vendor_limits_caps(profile, joints)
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


def envelope_top(profile) -> float:
    """The fastest any joint of the `envelope` class may go (rad/s): the evidence ceiling, under the operator mode's
    joint cap."""
    from roplay.embodiment.profile import speed_ceiling
    from roplay.robot.speed_policy import session_top

    return min(float(speed_ceiling(profile)), float(session_top(profile)))


def envelope_caps(profile, joints: Sequence[str]) -> Tuple[Caps, Dict[str, Any]]:
    """(the `envelope` class's caps for a tape of `joints`, where each number comes from) (module doc): per joint its
    envelope speed (under `envelope_top`) x the planners' share and its envelope acceleration; the operator mode's
    link-point limit x the planners' share."""
    from roplay.motion.ik import _vel_margin
    from roplay.robot.speed_cap import LINK_SHARE

    env = profile.gesture_envelope
    if env is None:
        raise ValueError("the profile has no gesture_envelope: no envelope class")
    if miss := [j for j in joints if env.limit(j) is None]:
        raise ValueError(f"the gesture envelope has no limits for {', '.join(miss)}")
    top = envelope_top(profile)
    vel = np.array([min(env.limit(j).vel_rad_s, top) for j in joints], float)
    acc = np.array([env.limit(j).accel_rad_s2 for j in joints], float)
    link = profile.speed_caps.operator_link_speed_m_s
    dt = 1.0 / float(profile.control.joint_servo_rate_hz)
    return (Caps(vel * _vel_margin(), acc, None if not link else LINK_SHARE * float(link), top, dt),
            {"class": ENVELOPE, "joint_speed": "gesture_envelope.joints.<joint>.vel_rad_s, at most the evidence ceiling "
                                               "and the operator mode's joint cap, x the planners' share",
             "acc": "gesture_envelope.joints.<joint>.accel_rad_s2",
             "link": "speed_caps.operator_link_speed_m_s x the planners' share",
             "top_rad_s": top, "envelope_source": {profile.envelope_part(j): env.source.get(profile.envelope_part(j) or "")
                                                   for j in joints}})


def vendor_limits_top(profile) -> float:
    """The fastest any joint of the `vendor_limits` class may go (rad/s): the fastest joint's vendor limit."""
    from roplay.embodiment.profile import vendor_joint_limits

    lim = vendor_joint_limits(profile)
    if not lim:
        raise ValueError("the profile has no gesture_envelope: no vendor_limits class")
    return max(float(x.vel_rad_s) for x in lim.values())


def vendor_limits_joint_caps(profile) -> Dict[str, float]:
    """{joint: rad/s}: what a robot under the `vendor_limits` class enforces per joint -- each joint's vendor limit
    (profile.vendor_joint_limits), the caps the player lends RealG2 at play (gesture_player.vendor_use ->
    RealG2.use_vendor_limits) and a twin rehearsing at that class (SimRobot.vendor_caps). Empty: no vendor limits."""
    from roplay.embodiment.profile import vendor_joint_limits

    return {j: float(x.vel_rad_s) for j, x in (vendor_joint_limits(profile) or {}).items()}


def vendor_limits_caps(profile, joints: Sequence[str]) -> Tuple[Caps, Dict[str, Any]]:
    """(the `vendor_limits` class's caps for a tape of `joints`, where each number comes from) (module doc): per joint
    its vendor limit (profile.vendor_joint_limits) x the planners' share and its vendor acceleration; no link-point
    limit; the class's top the fastest joint's limit."""
    from roplay.embodiment.profile import vendor_joint_limits
    from roplay.motion.ik import _vel_margin

    lim = vendor_joint_limits(profile)
    if not lim:
        raise ValueError("the profile has no gesture_envelope: no vendor_limits class")
    if miss := [j for j in joints if j not in lim]:
        raise ValueError(f"the vendor limits have nothing for {', '.join(miss)}")
    vel = np.array([lim[j].vel_rad_s for j in joints], float)
    acc = np.array([lim[j].accel_rad_s2 for j in joints], float)
    top = vendor_limits_top(profile)
    dt = 1.0 / float(profile.control.joint_servo_rate_hz)
    return (Caps(vel * _vel_margin(), acc, None, top, dt),
            {"class": VENDOR_LIMITS,
             "joint_speed": "gesture_envelope.joints.<joint>.vel_rad_s (an arm joint at most "
                            "speed_caps.arm_firmware_vel_limit_rad_s) x the planners' share; no evidence ceiling, no "
                            "operator joint cap",
             "acc": "gesture_envelope.joints.<joint>.accel_rad_s2",
             "link": "none: the operator mode's link-point limit is off under the vendor's own contact detection",
             "top_rad_s": top, "envelope_source": {profile.envelope_part(j): profile.gesture_envelope.source.get(
                 profile.envelope_part(j) or "") for j in joints}})


# --- one joint speed (rad/s) instead of a class: the console's speed slider ------------------------------------------
def rule_points(profile) -> List[Dict[str, Any]]:
    """The points the speed rule runs through, all the profile's own numbers, slowest first: at the NEAR cap (the
    speed measured safe on the robot) the NEAR acceleration and link-point limit; at the transit class's speed (the
    profile's free-space class) its acceleration and the operator-only link-point limit. A point whose link limit
    the profile leaves unset has `link` None."""
    from roplay.robot.speed_policy import near_cap

    sc, classes = profile.speed_caps, profile.speed_classes
    pts = [{"v": float(near_cap(profile)), "from": NEAR, "link": sc.near_link_speed_m_s,
            "acc": float(classes.near_accel_rad_s2) if classes is not None else None}]
    if classes is not None and float(classes.transit.vel_rad_s) > pts[0]["v"]:
        pts.append({"v": float(classes.transit.vel_rad_s), "from": "transit", "acc": float(classes.transit.accel_rad_s2),
                    "link": sc.operator_link_speed_m_s})
    return pts


def _interp(v: float, xs: Sequence[float], ys: Sequence[Optional[float]]) -> Optional[float]:
    """Piecewise linear through (xs, ys), held flat past either end; None where a point it needs is None."""
    if any(y is None for y in ys):
        k = next((i for i, y in enumerate(ys) if y is None))
        if v >= xs[k] - 1e-12 or k == 0:
            return None
        xs, ys = xs[:k], ys[:k]
    return float(np.interp(v, xs, ys))


def limits_at(profile, v: float) -> Dict[str, Optional[float]]:
    """{acc rad/s^2, link m/s} at joint speed `v` by the rule: linear between `rule_points`, held at the end points
    beyond them (below the NEAR cap the NEAR numbers; above transit the transit ones: nothing measured says more)."""
    pts = rule_points(profile)
    xs = [p["v"] for p in pts]
    return {"acc": _interp(v, xs, [p["acc"] for p in pts]), "link": _interp(v, xs, [p["link"] for p in pts])}


def caps_at(profile, v: float, joints: Sequence[str]) -> Tuple[Caps, Dict[str, Any]]:
    """(the caps of a tape timed at joint speed `v` rad/s, where each number comes from): the planners' share of v per
    joint, the rule's acceleration (`limits_at`), the planners' share of the rule's link-point limit; refused above
    v. Never above the code's hard ceiling. At the NEAR cap these are the NEAR caps."""
    from roplay.embodiment.profile import HARD_CEILING_RAD_S
    from roplay.motion.ik import _vel_margin
    from roplay.robot.speed_cap import LINK_SHARE

    v = float(v)
    if not 0.0 < v <= HARD_CEILING_RAD_S + 1e-9:
        raise ValueError(f"a joint speed of {v:g} rad/s is outside (0, {HARD_CEILING_RAD_S:g}] (the hard ceiling)")
    lim = limits_at(profile, v)
    dt = 1.0 / float(profile.control.joint_servo_rate_hz)
    link = None if not lim["link"] else LINK_SHARE * float(lim["link"])
    return (Caps(v * _vel_margin(), lim["acc"], link, v, dt),
            {"speed_rad_s": v, "joint_speed": f"{v:g} rad/s x the planners' share",
             "acc": "the rule: linear between the profile's near and transit points",
             "link": "the rule: linear between the near and operator-only link limits, x the planners' share"})


def track_limits(model, joints: Sequence[str], share: float = TRACK_SHARE) -> Dict[str, float]:
    """{joint: rad/s} the twin's joint can follow at most, for the joints whose model sets such a ceiling: a joint
    with a passive damper d (N m s/rad) and an actuator force limit F (N m) reaches at most F / d (the damper takes
    all the force at that speed; gravity is compensated in the twin), times `share` to leave force to accelerate --
    unless the twin feeds the damper the joint's commanded velocity (roplay.sim.g2_model.DamperFeedforward, the
    servo's velocity feedforward: a passively damped joint with a position servo of its own name), which then no
    longer brakes it. Joints whose damping is the actuator's own (the arms: the force limit caps the sum) have none.

    The G2 twin until 12-12 fed nothing: the torso F 50 (the vendor URDF's effort) / d 600 (roplay.sim.g2_model.TORSO_KV)
    = 0.083 rad/s, the head 50 / 80 = 0.63, under the vendor's ratings (1.21, 2.5) and its own motions. Since 12-12 the
    torso and head dampers are fed forward: no G2 joint has such a ceiling, and manifests made before keep the ones
    they were timed under."""
    from roplay.sim.g2_model import DamperFeedforward

    fed = {model.actuator(i).name for i, _, _ in DamperFeedforward.select(model, joints)}
    out: Dict[str, float] = {}
    for j in joints:
        if j in fed:
            continue
        jid = model.joint(j).id
        d = float(model.dof_damping[model.jnt_dofadr[jid]])
        f = None
        try:  # (an actuator of the joint's name, as the twin builds them)
            a = model.actuator(j)
            if a.forcelimited:
                f = float(np.abs(a.forcerange).max())
        except KeyError:
            pass
        if f is None and model.jnt_actfrclimited[jid]:
            f = float(np.abs(model.jnt_actfrcrange[jid]).max())
        if d > 0 and f:
            out[j] = share * f / d
    return out


def with_track_limits(c: Caps, joints: Sequence[str], limits: Dict[str, float]) -> Caps:
    """The caps with each joint's speed at most its twin ceiling (`track_limits`): one speed per tape column."""
    vel = np.broadcast_to(np.asarray(c.vel, float), (len(joints),)).copy()
    for k, j in enumerate(joints):
        if j in limits:
            vel[k] = min(vel[k], float(limits[j]))
    return Caps(vel, c.acc, c.link, c.cap, c.dt)


def twin_profile(profile, c: Caps, name: str):
    """A copy of `profile`, in memory only, that enforces speed class `name`'s caps instead of the NEAR ones: for
    the twin that replays a tape timed under it (module doc). `near`: the profile itself."""
    if name == NEAR:
        return profile
    from roplay.robot.speed_cap import LINK_SHARE

    top = float(c.cap)
    # (always marked, also under the hard ceiling: RealG2 and the profile loader refuse a marked profile, so this
    # copy can only ever drive a twin)
    control = {"max_joint_vel_rad_s": top, "max_joint_vel_clear_rad_s": top, "twin_vel_override": top}
    # the link limit the caps were planned under a share of (a class: the operator-only limit; a speed: the rule's)
    speed_caps = profile.speed_caps.model_copy(update={"near_link_speed_m_s": None if not c.link else float(
        c.link) / LINK_SHARE})
    update: Dict[str, Any] = {"control": profile.control.model_copy(update=control), "speed_caps": speed_caps}
    acc = acc_of(c)
    if profile.speed_classes is not None and acc is not None:
        # (the twin's own planner -- the skill's ways in and out -- has one acceleration: the smallest of the tape's)
        update["speed_classes"] = profile.speed_classes.model_copy(update={"near_accel_rad_s2": float(np.min(acc))})
    return profile.model_copy(update=update)
