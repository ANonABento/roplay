"""Hardware-agnostic safety checks driven by an EmbodimentProfile.

Every backend runs these before sending a command; FakeRobot raises on any violation so tests
catch commands the real robot would reject or that break our own rules.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional

from roplay.embodiment.profile import EmbodimentProfile, speed_ceiling


class SafetyViolation(RuntimeError):
    pass


def position_violations(profile: EmbodimentProfile, q: Mapping[str, float]) -> List[str]:
    """Problems with a (partial or full) joint configuration; empty list = OK."""
    bad = []
    for name, val in q.items():
        if name not in profile.joints:
            bad.append(f"unknown joint {name}")
            continue
        lo, hi = profile.safe_range(name)
        if not lo <= val <= hi:
            bad.append(f"{name}={val:+.4f} outside safe range [{lo:+.4f}, {hi:+.4f}]")
    for rule in profile.safety_rules.sum_abs_max:
        if all(j in q for j in rule.joints):
            s = sum(abs(q[j]) for j in rule.joints)
            if s > rule.max:
                bad.append(f"sum|{'+'.join(rule.joints)}|={s:.3f} > {rule.max}")
    return bad


def step_violations(
    profile: EmbodimentProfile, current: Mapping[str, float], target: Mapping[str, float], dt: float,
    cap_rad_s: Optional[float] = None,
) -> List[str]:
    """Joints that would move faster than the profile's velocity cap over dt seconds. `cap_rad_s`: the cap in
    force this tick (roplay.robot.speed_cap.current_cap: a governor's, or the operator-only session's; None: the
    NEAR cap); never above the profile's CLEAR cap nor the code's hard ceiling (speed_ceiling: a twin-only copy's
    simulated arm may lift it; RealG2 clips `cap_rad_s` at the bare HARD_CEILING_RAD_S first)."""
    if cap_rad_s is None:
        cap_rad_s = profile.control.max_joint_vel_rad_s
    cap = min(cap_rad_s, profile.control.clear_cap(), speed_ceiling(profile)) * dt + 1e-9
    return [
        f"{n} step {target[n] - current[n]:+.4f} rad in {dt * 1e3:.0f} ms exceeds {cap:.4f}"
        for n in target
        if abs(target[n] - current[n]) > cap
    ]


def clamp_to_safe(profile: EmbodimentProfile, q: Mapping[str, float]) -> Dict[str, float]:
    out = {}
    for n, v in q.items():
        lo, hi = profile.safe_range(n)
        out[n] = min(max(v, lo), hi)
    return out


def project_to_safe(profile: EmbodimentProfile, q: Mapping[str, float], margin: float = 0.002) -> Dict[str, float]:
    """`q` moved the least it takes to pass position_violations with `margin` to spare: each joint into its
    safe range, then any coupled |a|+|b|+... over its cap scaled back onto it. For replaying a recorded
    (twin, measured) path: the twin's joints overshoot their commands by a hair, and a coupled cap the plan
    kept to the mrad (robot day 12-05: |l_joint6|+|l_joint7| = 1.920 > 1.92) would refuse the replay.
    Both sets are convex, so a straight joint move between projected waypoints stays inside too."""
    out = {}
    for n, v in q.items():
        lo, hi = profile.safe_range(n) if n in profile.joints else (-float("inf"), float("inf"))
        out[n] = min(max(v, lo + margin), hi - margin) if hi - lo > 2 * margin else min(max(v, lo), hi)
    for rule in profile.safety_rules.sum_abs_max:
        if all(j in out for j in rule.joints):
            s = sum(abs(out[j]) for j in rule.joints)
            if s > rule.max - margin > 0:
                k = (rule.max - margin) / s
                for j in rule.joints:
                    out[j] *= k
    return out
