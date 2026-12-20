"""Ping pong's fast mode and the twin's what-if knobs (pp-speed, 12-18; docs/research/pp_speed_1218.md).

Two switches, both read once per play process by scripts/play_rally_robot.py (shadow / returns / rally), both default
off -- with neither set nothing here changes a single number:

- ``ROPLAY_RALLY_FAST=1`` (rally only; robot or twin): the rally's own thresholds that the 12-18 abort anatomy found
  too tight, set to FAST below. It never raises the arm's joint cap (the play's --cap, still refused above
  speed_caps.rally_top_rad_s and the stop-test evidence), the link-point limit RealG2 enforces
  (speed_caps.operator_link_speed_m_s), the person rule, the body gap, the paddle's table / net clearance rules or the
  fast-ball rule: those are profile values or code outside the rally (roplay/robot/safety.py, RealG2), the user's call.
- ``ROPLAY_PP_RELAX=key=value,...`` (TWIN ONLY: refused on the robot): one-at-a-time what-ifs for the speed sweep,
  including the profile's rally numbers and caps the robot path refuses (a joint cap above the evidence, a plan
  acceleration above MAX_PLAY_ACC_RAD_S2, another link limit). Keys: RELAX_KEYS. The person rule and the arm's body
  gap are not keys: they are never relaxed.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

FAST_ENV = "ROPLAY_RALLY_FAST"
RELAX_ENV = "ROPLAY_PP_RELAX"

# ROPLAY_RALLY_FAST=1: the values the 12-18 sweep supports (docs/research/pp_speed_1218.md, proposal). Each is a rally
# module constant (rally_play / lowcap / robot_play), not a profile number. Filled from the sweep's results.
FAST: Dict[str, float] = {
    # plans at the vendor gestures' arm acceleration (robot_play.MAX_PLAY_ACC_RAD_S2 22, already allowed by --acc 22):
    # cap 2.0, twin real-noise eye, 10 seeds at 17.4 vs 3+7 seeds at 22: returns 15.4 -> 27.0 % (sweep table)
    "acc": 22.0,
    # the in-swing lag rule only within 6 cm of the clearance limit (rally_play.WATCH_LAG_NEAR_M): all 16 in-swing stops
    # of the sweep were this rule 19.7-47 cm over the table; the floor rule is unchanged
    "watch_near": 0.06,
    # re-plans / re-aims branch at the command's path time (rally_play.UPDATE_AT_CMD): commanded acceleration p99 at
    # cap 2.0 / acc 22 77 -> 36 rad/s^2 (the vendor servo bound 21-24), returns 21.8 -> 20.1 % (10 seeds, within noise)
    "cmdtime": 1.0,
}

# what each key sets (module, attribute); "cfg." = the rally's RallyConfig field (the gate shares it)
RELAX_KEYS = {
    "watch_m": ("roplay.rally.rally_play", "WATCH_M"),          # in-swing table / net watch: floor above the limit (m)
    "watch_lag": ("roplay.rally.rally_play", "WATCH_LAG_M"),    # ... and the paddle's lag under its plan window (m)
    "window": ("roplay.rally.rally_play", "WINDOW_S"),          # ... the plan window it is judged against (s)
    "watch_near": ("roplay.rally.rally_play", "WATCH_LAG_NEAR_M"),  # ... the lag rule only within this of the limit (m)
    "correct_min": ("roplay.rally.rally_play", "CORRECT_MIN_S"),  # no re-aim closer to contact than this (s)
    "lead": ("roplay.rally.rally_play", "LAG_S"),               # the command leads its plan by this (s)
    "cmdtime": ("roplay.rally.rally_play", "UPDATE_AT_CMD"),    # 1: re-plans / re-aims branch at the command's time
    "fast_margin": (("roplay.rally.swing", "FAST_MARGIN"), ("roplay.rally.rally_play", "FAST_MARGIN")),  # plan gate room (m)
    "edge": (("roplay.rally.swing", "SWING_EDGE_M"), ("roplay.rally.rally_play", "SWING_EDGE_M")),  # paddle to table body (m)
    "min_lead": ("roplay.rally.lowcap", "MIN_LEAD_S"),          # shortest stroke start -> contact (s)
    "plan_frac": ("roplay.rally.robot_play", "PLAN_FRAC"),      # plans use this share of the cap
    "table_clear": ("cfg", "table_clearance_m"),                # profile rally block (twin only)
    "net_clear": ("cfg", "net_clearance_m"),                    # profile rally block (twin only)
    "ball_speed": ("cfg", "max_safe_ball_speed_ms"),            # the fast-ball rule (twin only)
    # handled by the caller (not module constants): link (m/s or "none"), acc (rad/s^2), cap_whatif (1: a twin cap above
    # the stop-test evidence)
    "link": None, "acc": None, "cap_whatif": None,
}
NEVER = ("person_reach_m", "reach_margin", "body_gap", "SWING_BODY_GAP", "REACH_MARGIN_M")


def fast_on(env=None) -> bool:
    e = os.environ if env is None else env
    return (e.get(FAST_ENV) or "").strip().lower() in ("1", "on", "true", "yes")


def parse_relax(text: Optional[str]) -> Dict[str, Any]:
    """'watch_lag=0.06,link=none' -> {'watch_lag': 0.06, 'link': 'none'}. Unknown or never-relaxed keys: ValueError."""
    out: Dict[str, Any] = {}
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        k, _, v = part.partition("=")
        k = k.strip()
        if k in NEVER or k not in RELAX_KEYS:
            raise ValueError(f"{RELAX_ENV}: {k!r} is not a what-if key ({', '.join(sorted(RELAX_KEYS))}); the person rule "
                             f"and the body gap are never relaxed")
        v = v.strip()
        out[k] = v if v in ("none", "inf", "off") else float(v)
    return out


def relax_from_env(env=None) -> Dict[str, Any]:
    e = os.environ if env is None else env
    return parse_relax(e.get(RELAX_ENV))


def _set(target, value, rally) -> Any:
    import importlib

    mod, attr = target
    if mod == "cfg":
        old = getattr(rally.cfg, attr)
        setattr(rally.cfg, attr, float(value))
        return old
    m = importlib.import_module(mod)
    old = getattr(m, attr)
    if value in ("none", "inf", "off"):
        value = None if attr == "SWING_EDGE_M" else float("inf") if attr != "WATCH_M" else -float("inf")
    setattr(m, attr, value)
    return old


def apply(rally, values: Dict[str, Any], twin: bool) -> Dict[str, Any]:
    """Set `values` (RELAX_KEYS names; the caller handles link / acc / cap_whatif). cfg keys and anything from
    ROPLAY_PP_RELAX are the twin's only (the caller refuses them on the robot). Returns {key: (old, new)}."""
    done = {}
    for k, v in values.items():
        tgt = RELAX_KEYS.get(k)
        if tgt is None:
            continue
        if not twin and isinstance(tgt, tuple) and tgt[0] == "cfg":
            raise ValueError(f"{k}: a profile rally number -- not changed on the robot by a switch")
        targets = tgt if isinstance(tgt[0], tuple) else (tgt,)
        old = None
        for t in targets:
            old = _set(t, v, rally)
        done[k] = (old, v)
    return done
