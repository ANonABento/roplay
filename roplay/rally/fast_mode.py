"""Ping pong's fast mode and the twin's what-if knobs (pp-speed, 12-18; docs/research/pp_speed_1218.md).

Two switches, both read once per play process by scripts/play_rally_robot.py (shadow / returns / rally), both default
off -- with neither set nothing here changes a single number. (pp-robotpath 12-22: plus the command-smoothness switches,
ROPLAY_RALLY_CMDTIME / ROPLAY_RALLY_ACC_CLIP, which default ON in the play stages: MOTION_DEFAULTS.)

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
    # (pp-robotpath 12-22: "cmdtime" -- re-plans / re-aims branching at the command's path time -- left this bundle for
    # its own switch, ROPLAY_RALLY_CMDTIME below: it is a smoothness fix, not a threshold)
}

# pp-robotpath (12-22): the command's smoothness, each its own switch (read once per play process; see MOTION_DEFAULTS
# for what an unset variable means):
# - ROPLAY_RALLY_CMDTIME=1/0: rally_play.UPDATE_AT_CMD -- re-plans / re-aims branch at the command's path time (12-18,
#   pp-speed: commanded acceleration p99 77 -> 36 rad/s^2 at cap 2.0 / acc 22, returns within noise)
# - ROPLAY_RALLY_ACC_CLIP=<rad/s^2>/0: rally_play.ACC_CLIP_RAD_S2 -- the command's per-tick acceleration bound
CMDTIME_ENV = "ROPLAY_RALLY_CMDTIME"
ACC_CLIP_ENV = "ROPLAY_RALLY_ACC_CLIP"
ACC_CLIP_RAD_S2 = 30.0  # the clip when on: over the plans' own acceleration (<= robot_play.MAX_PLAY_ACC_RAD_S2 22 with a
# sampling margin) so a planned stroke is never clipped, far under the steps it removes (single ticks ~390)
# unset variables: both ON for the play stages since pp-robotpath (12-22 twin A/B, returns at cap 1.5, Thor-like plan
# time, 0.09 s budget, 10 paired seeds x 10 hand feeds: in-point commanded acceleration max 216 -> 30 rad/s^2, p99.9 140
# -> 28, returns +0.7 +- 3.2 points; docs/research/pp_1222_pp-robotpath.md). rally_play's module values stay off, so the
# twin scorecard (rally_eval) is unchanged. ROPLAY_RALLY_CMDTIME=0 / ROPLAY_RALLY_ACC_CLIP=0: the 12-18 behaviour
MOTION_DEFAULTS = {"cmdtime": True, "acc_clip": ACC_CLIP_RAD_S2}

# what each key sets (module, attribute); "cfg." = the rally's RallyConfig field (the gate shares it)
RELAX_KEYS = {
    "watch_m": ("roplay.rally.rally_play", "WATCH_M"),          # in-swing table / net watch: floor above the limit (m)
    "watch_lag": ("roplay.rally.rally_play", "WATCH_LAG_M"),    # ... and the paddle's lag under its plan window (m)
    "window": ("roplay.rally.rally_play", "WINDOW_S"),          # ... the plan window it is judged against (s)
    "watch_near": ("roplay.rally.rally_play", "WATCH_LAG_NEAR_M"),  # ... the lag rule only within this of the limit (m)
    "correct_min": ("roplay.rally.rally_play", "CORRECT_MIN_S"),  # no re-aim closer to contact than this (s)
    "lead": ("roplay.rally.rally_play", "LAG_S"),               # the command leads its plan by this (s)
    "cmdtime": ("roplay.rally.rally_play", "UPDATE_AT_CMD"),    # 1: re-plans / re-aims branch at the command's time
    "acc_clip": ("roplay.rally.rally_play", "ACC_CLIP_RAD_S2"),  # the command's per-tick acceleration bound (rad/s^2)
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


def _onoff(text: str) -> bool:
    return text.strip().lower() in ("1", "on", "true", "yes")


def motion_switches(env=None) -> Dict[str, Any]:
    """{"cmdtime": bool, "acc_clip": rad/s^2 or None} from ROPLAY_RALLY_CMDTIME / ROPLAY_RALLY_ACC_CLIP (unset:
    MOTION_DEFAULTS). ACC_CLIP: 1/on = ACC_CLIP_RAD_S2, 0/off = none, a number = that bound (>= 5, else ValueError)."""
    e = os.environ if env is None else env
    out = dict(MOTION_DEFAULTS)
    c = e.get(CMDTIME_ENV)
    if c is not None and c.strip():
        out["cmdtime"] = _onoff(c)
    a = (e.get(ACC_CLIP_ENV) or "").strip().lower()
    if a:
        if a in ("1", "on", "true", "yes"):
            out["acc_clip"] = ACC_CLIP_RAD_S2
        elif a in ("0", "off", "false", "no", "none"):
            out["acc_clip"] = None
        else:
            v = float(a)
            if v < 5.0:
                raise ValueError(f"{ACC_CLIP_ENV}={a}: under 5 rad/s^2 the command can't follow a stroke")
            out["acc_clip"] = v
    return out


def apply_motion(values: Dict[str, Any]) -> Dict[str, Any]:
    """Set rally_play.UPDATE_AT_CMD / ACC_CLIP_RAD_S2 from motion_switches(); {key: (old, new)}."""
    import roplay.rally.rally_play as rp

    done = {"cmdtime": (rp.UPDATE_AT_CMD, bool(values["cmdtime"])), "acc_clip": (rp.ACC_CLIP_RAD_S2, values["acc_clip"])}
    rp.UPDATE_AT_CMD = bool(values["cmdtime"])
    rp.ACC_CLIP_RAD_S2 = values["acc_clip"]
    return done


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
        value = None if attr in ("SWING_EDGE_M", "ACC_CLIP_RAD_S2") else float("inf") if attr != "WATCH_M" else -float("inf")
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
