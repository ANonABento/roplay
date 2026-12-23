"""The console's Safety page: the guards that exist in code and the speed limits, each with what it applies to.

    guards   configs/library/actions/_guards.yaml (roplay.library.load_guards): what each checks, its code, the safety
             modes it runs under. Which skills name it is the skill list's (roplay/factory/bench/entries.py `guards`)
    limits   the robot profile's speed numbers and the code's hard ceiling, read where they live (nothing copied):
             the cap measured safe today (NEAR), its acceleration and link-point ("hand") limit, the clear cap, the
             speed classes, the operator-only link limit, the stop model and the stop tests the profile records

Each limit says when it holds (`when`) and which skills it holds for (`applies`: gesture / planned / learned; the page
lists the skills). Read-only; nothing here changes a limit.

    from roplay.library import safety
    safety.safety()   # {"guards": [...], "limits": [...], "profile": <file>}
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

MOVING = ["gesture", "planned", "learned"]  # the skills that move the robot (the skill list's chips)
ALWAYS, NEAR_RUN, CLEAR_RUN = "always", "every run today", "only when nobody is within reach (person watch or operator-only)"


def _limit(id: str, title: str, value: Optional[float], unit: str, source: str, when: str, note: str = "",
           applies: Optional[List[str]] = None) -> Dict[str, Any]:
    return {"id": id, "title": title, "value": value, "unit": unit, "source": source, "when": when, "note": note,
            "applies": list(applies if applies is not None else MOVING)}


def limits(profile) -> List[Dict[str, Any]]:
    from roplay.embodiment.profile import HARD_CEILING_RAD_S, SPEED_CLASSES
    from roplay.robot.speed_policy import near_cap

    P, c, sc, sk = profile, profile.control, profile.speed_caps, profile.speed_classes
    out = [
        _limit("hard_ceiling", "Hard ceiling", HARD_CEILING_RAD_S, "rad/s",
               "code: roplay/embodiment/profile.py HARD_CEILING_RAD_S (the Thor's Servo keeps the same number)", ALWAYS,
               "No profile, setting or flag can raise it. The console's speed slider ends here."),
        _limit("near_cap", "Safe on the robot today", near_cap(P), "rad/s", "profile control.max_joint_vel_rad_s", NEAR_RUN,
               "Any joint. The cap measured safe with people near: Play on robot needs a twin run at or under it."),
    ]
    if sk is not None:
        out.append(_limit("near_acc", "Acceleration at today's cap", sk.near_accel_rad_s2, "rad/s²",
                          "profile speed_classes.near_accel_rad_s2", NEAR_RUN, "No speed class accelerates faster near people."))
    if sc.near_link_speed_m_s:
        out.append(_limit("near_link", "Hand speed at today's cap", sc.near_link_speed_m_s, "m/s",
                          "profile speed_caps.near_link_speed_m_s", NEAR_RUN,
                          "Every link point the commanded joints move (ISO 10218 reduced speed); a step above it is refused."))
    out.append(_limit("clear_cap", "Clear cap", c.clear_cap(), "rad/s",
                      "profile control.max_joint_vel_clear_rad_s (unset: the transit class)", CLEAR_RUN,
                      "Twin only until measured on the robot; the bench runs faster speeds on a marked twin-only copy."))
    if sk is not None:
        for n in SPEED_CLASSES:
            k = sk.get(n)
            out.append(_limit(f"class_{n}", f"Speed class: {n}", k.vel_rad_s, "rad/s", f"profile speed_classes.{n}",
                              CLEAR_RUN, f"Acceleration {k.accel_rad_s2:g} rad/s². Near people every class runs at most "
                              "today's cap.", ["planned"]))
    if sc.operator_link_speed_m_s:
        out.append(_limit("operator_link", "Hand speed, operator only", sc.operator_link_speed_m_s, "m/s",
                          "profile speed_caps.operator_link_speed_m_s", CLEAR_RUN,
                          "With ROPLAY_OPERATOR_ONLY=1: only the operator at the e-stop is near."))
    stops = [list(x) for x in sc.measured_stops]
    out.append(_limit("stop_model", "Stop model", sc.stop_brake_rad_s2, "rad/s²",
                      "profile speed_caps: stop_brake_rad_s2, stop_even_decel_rad_s2, tracking_lag_s, measured_stops",
                      ALWAYS, f"Braking {sc.stop_brake_rad_s2:g} rad/s² after a {sc.tracking_lag_s * 1000:.0f} ms lag, or "
                      f"{sc.stop_even_decel_rad_s2:g} rad/s² evenly over the stop. Stop tests recorded in the profile: "
                      + (f"{len(stops)} ([cap, stop m, stop s]: {stops})" if stops else "none (speed_caps.measured_stops "
                         "is empty)") + "."))
    return out


def safety() -> Dict[str, Any]:
    from roplay.embodiment.profile import ROBOT_CONFIG_DIR, load_profile
    from roplay.factory.planner.skill import PROFILE
    from roplay.library import load_guards
    from roplay.library.view import rel

    P = load_profile(PROFILE)
    guards = [{"id": k, "summary": g.summary, "code": list(g.code), "modes": list(g.modes), "source": g.source}
              for k, g in load_guards().items()]
    return {"guards": guards, "limits": limits(P), "profile": rel(ROBOT_CONFIG_DIR / f"{PROFILE}.yaml")}
