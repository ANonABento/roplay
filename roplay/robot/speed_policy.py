"""Phase-based, human-like arm speed (docs/research/dynamic_speed.md): fast through free space, slow and careful
near contact, every number from the robot profile.

A person's reach has a fast, ballistic transport phase and a slow homing-in phase near the target (Woodworth
1899; the two-component model, Elliott et al. 2001, Psychol. Bull. 127:342), each with a smooth bell-shaped
speed profile (Flash & Hogan 1985, J. Neurosci. 5:1688). The planner times each segment with the class of what
it is doing:

    transit    free space: the reach toward the pre-grasp, the carry to the bin, the way home       (fast)
    approach   the last `approach_dist_m` into the pre-grasp / grasp, the lift-off, the lower into the bin
    contact    the fingers on the item: the lift probe, a put-back                                  (slowest)

(profile `speed_classes`: vel_rad_s, accel_rad_s2 each). The timing (roplay.motion.timing) is time-optimal per
segment under its class, jerk-limited, with no stop between classes (the speed blends down into the slower one).

Who may run the class speeds -- the people rule, unchanged in spirit:
- NEAR (default: someone is or may be within reach): every class is capped at control.max_joint_vel_rad_s and
  speed_classes.near_accel_rad_s2, every link point at speed_caps.near_link_speed_m_s. Today's demo 1.
- CLEAR (a person watch, roplay.robot.speed_cap.SpeedGovernor, positively sees nobody within reach + the
  separation distance): the class speeds; the governor's envelope (rad/s) caps them each tick.
- OPERATOR-ONLY (ROPLAY_OPERATOR_ONLY=1, an explicit, logged session flag, default off): only the operator at the
  e-stop is near. The class speeds, every link point under speed_caps.operator_link_speed_m_s (a profile value the
  user sets on robot day; unset, the flag refuses to start). Ignored on a robot with a governor (its watch rules).

Never above HARD_CEILING_RAD_S (code, roplay.embodiment.profile), whatever the profile or a flag says -- except a
twin-only in-memory copy's simulated arm (profile.speed_ceiling: control.twin_vel_override, refused in any file).
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional, Tuple

from roplay.embodiment.profile import SPEED_CLASSES, speed_ceiling

OPERATOR_ENV = "ROPLAY_OPERATOR_ONLY"
LOOKAHEAD_ENV = "ROPLAY_LOOKAHEAD"
# a profile without `speed_classes` (test fixtures, another robot not yet tuned): every class at the NEAR cap and
# this acceleration (the pre-12-08 configs/motion_timing.yaml accel_rad_s2)
LEGACY_ACCEL_RAD_S2 = 0.5


def _on(v: Optional[str]) -> bool:
    return (v or "").strip().lower() in ("1", "on", "true", "yes")


def operator_only(profile, env=None, log=None) -> bool:
    """The operator-only session flag (ROPLAY_OPERATOR_ONLY), checked once when a robot is made. On: prints a loud
    line (and `log`s it). Refuses (ValueError) when the profile has no speed classes or no
    speed_caps.operator_link_speed_m_s: the user sets that value, nothing here picks one."""
    e = os.environ if env is None else env
    if not _on(e.get(OPERATOR_ENV)):
        return False
    lv = profile.speed_caps.operator_link_speed_m_s
    if profile.speed_classes is None:
        raise ValueError(f"{OPERATOR_ENV}=1 but the profile has no speed_classes")
    if not lv:
        raise ValueError(f"{OPERATOR_ENV}=1 but speed_caps.operator_link_speed_m_s is not set in the profile: "
                         f"set it (m/s) first (docs/research/dynamic_speed.md, robot-day steps)")
    top = session_top(profile)
    msg = (f"!!! OPERATOR-ONLY SPEED ({OPERATOR_ENV}=1): only the operator at the e-stop may be near the robot. "
           f"Class speeds transit/approach/contact = {_cls_text(profile)} rad/s (cap {top:g}), link points "
           f"<= {lv:g} m/s. Hand on the e-stop. !!!")
    print(msg, file=sys.stderr, flush=True)
    print(msg, flush=True)
    if log is not None and log is not print:
        log(msg)
    return True


def _cls_text(profile) -> str:
    c = profile.speed_classes
    return "/".join(f"{c.get(n).vel_rad_s:g}" for n in SPEED_CLASSES) if c is not None else "-"


def near_cap(profile) -> float:
    return min(float(profile.control.max_joint_vel_rad_s), speed_ceiling(profile))


def session_top(profile) -> float:
    """The fastest any class may run (rad/s): the profile's CLEAR cap (= the transit class unless set), under the
    hard ceiling."""
    return min(float(profile.control.clear_cap()), speed_ceiling(profile))


def rally_top(profile) -> float:
    """Ping pong's top joint speed (rad/s) on the real arm in the operator-only session (user 12-17: "arm can go
    higher"): speed_caps.rally_top_rad_s under the speed ceiling (the hard ceiling and the stop-test evidence), never
    below session_top; unset: session_top. Only the rally robot path asks for it (robot_play.speed_refusal,
    RealG2.use_rally_top); session_top stays every other program's top."""
    top = session_top(profile)
    v = getattr(profile.speed_caps, "rally_top_rad_s", None)
    return top if not v else max(top, min(float(v), speed_ceiling(profile)))


def class_limits(profile, cap_now: float) -> Dict[str, Tuple[float, float]]:
    """{class: (vel rad/s, accel rad/s^2)} under the cap in force now (`cap_now`: roplay.robot.speed_cap.current_cap).
    At NEAR (cap_now at or below the NEAR cap) every class is also capped at near_accel_rad_s2."""
    cap = min(float(cap_now), speed_ceiling(profile))
    near = cap <= near_cap(profile) + 1e-9
    sc = profile.speed_classes
    out = {}
    if sc is None:
        _say_legacy(profile)
    for n in SPEED_CLASSES:
        if sc is None:
            out[n] = (cap, LEGACY_ACCEL_RAD_S2)
            continue
        c = sc.get(n)
        acc = min(c.accel_rad_s2, sc.near_accel_rad_s2) if near else c.accel_rad_s2
        out[n] = (min(c.vel_rad_s, cap), acc)
    return out


_LEGACY_SAID: set = set()


def _say_legacy(profile) -> None:
    """Audit RT-38: a profile without speed_classes falls back silently no more (once per embodiment)."""
    eid = getattr(profile, "embodiment_id", "?")
    if eid not in _LEGACY_SAID:
        _LEGACY_SAID.add(eid)
        print(f"[speed] {eid}: no speed_classes in the profile -- every class at the NEAR cap and "
              f"{LEGACY_ACCEL_RAD_S2} rad/s^2 (the legacy fallback)", file=sys.stderr, flush=True)


def default_class(profile) -> str:
    return profile.speed_classes.default if profile.speed_classes is not None else "approach"


def approach_dist(profile) -> float:
    return profile.speed_classes.approach_dist_m if profile.speed_classes is not None else 0.0


def mode(robot) -> str:
    """"near" | "operator" | "clear" (a governor positively clear) | "between" (its envelope on the way)."""
    gov = getattr(robot, "speed_cap", None)
    if gov is not None:
        lim = gov.limit_at(robot.now())
        return "near" if lim <= gov.near + 1e-9 and gov.target == "near" else "clear" if lim >= gov.clear - 1e-9 else "between"
    return "operator" if getattr(robot, "operator_only", False) else "near"


def lookahead_default(profile, operator: bool, env=None) -> Optional[str]:
    """RealG2's lookahead switch: ROPLAY_LOOKAHEAD when it is set (also "0": off on purpose); unset, "uniform" when
    this session may run faster than speed_classes.lookahead_above_rad_s (the operator-only flag), else off."""
    e = os.environ if env is None else env
    if e.get(LOOKAHEAD_ENV) is not None:
        return None  # (the caller reads the env itself)
    sc = profile.speed_classes
    if operator and sc is not None and session_top(profile) > sc.lookahead_above_rad_s:
        return "uniform"
    return None


def lookahead_lead_s(profile) -> float:
    """The starting uniform lookahead lead (s): the profile's lookahead.lead_s (RealG2 adapts it: lead_adapt)."""
    return float(profile.lookahead.lead_s)
